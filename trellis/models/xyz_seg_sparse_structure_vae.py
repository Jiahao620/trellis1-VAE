"""XYZ + Segmentation Sparse Structure VAE.

Extends ``SparseStructureEncoder`` / ``SparseStructureDecoder`` to:

  * take per-voxel part-id embeddings as extra encoder input (like
    ``SegSparseStructureEncoder`` in meshy_part);
  * accept both occupancy and XYZ channels as geometric input
    (``in = [occ, xyz, part_embed]``, 1 + 3 + D_pe);
  * expose a prompt-conditioned segmentation head on the decoder side,
    alongside the existing XYZ regression output;
  * optionally carry learnable uncertainty-weighting scalars
    ``log_var_xyz`` / ``log_var_seg`` on the encoder (Kendall 2018)
    so the trainer can balance the XYZ and seg losses automatically.

Architecturally the decoder can also fork its last ``split_last_n``
residual blocks into separate XYZ and seg branches so the two tasks
stop competing over the final-stage features.

Semantics:
    - Encoder averages part embeddings over parts that hit each voxel
      (scatter-add + count-divide). On every training forward pass the
      embedding rows are permuted so the model cannot latch onto "part
      id 0 = leg" etc. — only "same id ⇔ same part".
    - Decoder returns XYZ regression for every voxel (as the plain XYZ
      decoder did). When prompt voxels are supplied, it additionally
      returns per-prompt mask logits over a supplied set of active
      voxels via a residual-MLP head. The XYZ path is unchanged — the
      seg head is a side branch over the final 64^3 feature map.
"""

from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F

import copy

from .sparse_structure_vae import (
    SparseStructureEncoder,
    SparseStructureDecoder,
)
from ..modules.utils import convert_module_to_f16, convert_module_to_f32


class XYZSegSparseStructureEncoder(SparseStructureEncoder):
    """SS VAE encoder with XYZ + OCC geometry and part-id embeddings.

    Args:
        xyz_channels: channels of the XYZ part of the input (3).
        occ_channels: channels of the occupancy part of the input (1).
        latent_channels: channels of the latent representation.
        num_res_blocks: residual blocks at each resolution.
        channels: channel widths of the encoder stages.
        num_parts: rows in the part-embedding table (>= dataset K_max).
        part_embed_dim: dimension of each part embedding row (D_pe).
        shuffle_part_embed: permute embedding rows per forward pass in
            train mode so the numeric id carries no fixed semantics.
        num_res_blocks_middle: residual blocks in the middle stage.
        norm_type: normalization type.
        use_fp16: whether to use FP16.
    """

    def __init__(
        self,
        xyz_channels: int,
        occ_channels: int,
        latent_channels: int,
        num_res_blocks: int,
        channels: List[int],
        num_parts: int = 32,
        part_embed_dim: int = 64,
        shuffle_part_embed: bool = True,
        num_res_blocks_middle: int = 2,
        norm_type: Literal["group", "layer"] = "layer",
        use_fp16: bool = False,
        use_uncertainty_weighting: bool = False,
    ):
        geom_channels = xyz_channels + occ_channels
        super().__init__(
            in_channels=geom_channels + part_embed_dim,
            latent_channels=latent_channels,
            num_res_blocks=num_res_blocks,
            channels=channels,
            num_res_blocks_middle=num_res_blocks_middle,
            norm_type=norm_type,
            use_fp16=use_fp16,
        )
        self.xyz_channels = xyz_channels
        self.occ_channels = occ_channels
        self.geom_channels = geom_channels
        self.num_parts = num_parts
        self.part_embed_dim = part_embed_dim
        self.shuffle_part_embed = shuffle_part_embed

        self.part_embedding = nn.Embedding(num_parts, part_embed_dim)
        nn.init.normal_(self.part_embedding.weight, std=0.02)

        # Kendall-style uncertainty weighting scalars. Parked on the
        # encoder (rather than a standalone module) so they are
        # automatically included in the optimizer / DDP / checkpointing.
        self.use_uncertainty_weighting = use_uncertainty_weighting
        if use_uncertainty_weighting:
            self.log_var_xyz = nn.Parameter(torch.zeros(1))
            self.log_var_seg = nn.Parameter(torch.zeros(1))

    def _build_input(
        self,
        x_geom: torch.Tensor,
        part_membership: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Concatenate geom input with a per-voxel mean part embedding."""
        N = x_geom.shape[0]
        R = x_geom.shape[-1]
        device = x_geom.device
        dtype = x_geom.dtype

        if part_membership is None:
            pe = x_geom.new_zeros(N, self.part_embed_dim, R, R, R)
            return torch.cat([x_geom, pe], dim=1)

        batch_idx, coords, part_id = part_membership
        batch_idx = batch_idx.to(device=device, dtype=torch.long)
        coords = coords.to(device=device, dtype=torch.long)
        part_id = part_id.to(device=device, dtype=torch.long).clamp(0, self.num_parts - 1)

        weight = self.part_embedding.weight
        if self.shuffle_part_embed and self.training:
            perm = torch.randperm(self.num_parts, device=weight.device)
            weight = weight[perm]
        emb_vecs = F.embedding(part_id, weight).to(dtype=dtype)   # [M, D_pe]

        pe = torch.zeros(N, R, R, R, self.part_embed_dim, device=device, dtype=dtype)
        count = torch.zeros(N, R, R, R, 1, device=device, dtype=dtype)
        ones = torch.ones(coords.shape[0], 1, device=device, dtype=dtype)

        pe.index_put_(
            (batch_idx, coords[:, 0], coords[:, 1], coords[:, 2]),
            emb_vecs, accumulate=True,
        )
        count.index_put_(
            (batch_idx, coords[:, 0], coords[:, 1], coords[:, 2]),
            ones, accumulate=True,
        )
        pe = pe / count.clamp(min=1)
        pe = pe.permute(0, 4, 1, 2, 3).contiguous()   # [N, D_pe, R, R, R]

        # Mask the embedding to occupied voxels only (occ is the first
        # occ_channels of x_geom); avoids leaking id-prior into empty space.
        occ = (x_geom[:, :self.occ_channels].sum(dim=1, keepdim=True) > 0).to(dtype)
        pe = pe * occ
        return torch.cat([x_geom, pe], dim=1)

    def forward(
        self,
        xyz: torch.Tensor,
        occ: torch.Tensor,
        part_membership: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        sample_posterior: bool = False,
        return_raw: bool = False,
    ) -> torch.Tensor:
        x_geom = torch.cat([occ, xyz], dim=1)
        x_in = self._build_input(x_geom, part_membership)

        h = self.input_layer(x_in)
        h = h.type(self.dtype)

        for block in self.blocks:
            h = block(h)
        h = self.middle_block(h)

        h = h.type(x_geom.dtype)
        h = self.out_layer(h)

        mean, logvar = h.chunk(2, dim=1)
        if sample_posterior:
            std = torch.exp(0.5 * logvar)
            z = mean + std * torch.randn_like(std)
        else:
            z = mean

        if return_raw:
            return z, mean, logvar
        return z


class XYZSparseStructureSegDecoder(SparseStructureDecoder):
    """XYZ decoder with a prompt-conditioned segmentation head.

    Args:
        out_channels, latent_channels, num_res_blocks, channels,
        num_res_blocks_middle, norm_type, use_fp16, occ_conditioned:
            inherited semantics from ``SparseStructureDecoder``.
        seg_mlp_layers: number of residual-MLP layers in the seg head.
        seg_mlp_expand: hidden expansion of each MLP layer.
    """

    def __init__(
        self,
        out_channels: int,
        latent_channels: int,
        num_res_blocks: int,
        channels: List[int],
        num_res_blocks_middle: int = 2,
        norm_type: Literal["group", "layer"] = "layer",
        use_fp16: bool = False,
        occ_conditioned: bool = False,
        occ_cond_channels: Optional[int] = None,
        seg_mlp_layers: int = 3,
        seg_mlp_expand: int = 1,
        split_last_n: int = 0,
    ):
        super().__init__(
            out_channels=out_channels,
            latent_channels=latent_channels,
            num_res_blocks=num_res_blocks,
            channels=channels,
            num_res_blocks_middle=num_res_blocks_middle,
            norm_type=norm_type,
            use_fp16=use_fp16,
            occ_conditioned=occ_conditioned,
            occ_cond_channels=occ_cond_channels,
        )
        self.seg_head_width = channels[-1]
        self.seg_mlp_layers = seg_mlp_layers
        self.seg_mlp_expand = seg_mlp_expand
        self.split_last_n = split_last_n

        # Fork the final stage into two branches so XYZ regression and
        # seg don't have to share the last few ResBlocks. We pop the
        # last ``split_last_n`` blocks out of ``self.blocks`` (shared
        # trunk), move them into ``xyz_branch`` and deep-copy into
        # ``seg_branch`` so both start from the same init.
        if split_last_n > 0:
            assert split_last_n <= len(self.blocks), \
                f"split_last_n={split_last_n} > total decoder blocks={len(self.blocks)}"
            split_blocks = list(self.blocks[-split_last_n:])
            remaining = list(self.blocks[:-split_last_n])
            self.blocks = nn.ModuleList(remaining)
            self.xyz_branch = nn.ModuleList(split_blocks)
            self.seg_branch = nn.ModuleList(
                [copy.deepcopy(b) for b in split_blocks]
            )
            if use_fp16:
                self.xyz_branch.apply(convert_module_to_f16)
                self.seg_branch.apply(convert_module_to_f16)
        else:
            self.xyz_branch = None
            self.seg_branch = None

        w = 2 * self.seg_head_width
        hidden = w * seg_mlp_expand
        layers = []
        for _ in range(seg_mlp_layers):
            layers.append(nn.Linear(w, hidden))
            layers.append(nn.GELU())
            if hidden != w:
                layers.append(nn.Linear(hidden, w))
                layers.append(nn.GELU())
        self.seg_mlp = nn.Sequential(*layers)
        self.seg_out = nn.Linear(w, 1)

    def convert_to_fp16(self) -> None:
        # Guard with getattr — super().__init__ calls this before our
        # override has finished setting xyz_branch / seg_branch.
        super().convert_to_fp16()
        xyz_b = getattr(self, "xyz_branch", None)
        seg_b = getattr(self, "seg_branch", None)
        if xyz_b is not None:
            xyz_b.apply(convert_module_to_f16)
        if seg_b is not None:
            seg_b.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        super().convert_to_fp32()
        xyz_b = getattr(self, "xyz_branch", None)
        seg_b = getattr(self, "seg_branch", None)
        if xyz_b is not None:
            xyz_b.apply(convert_module_to_f32)
        if seg_b is not None:
            seg_b.apply(convert_module_to_f32)

    def decode_features(
        self,
        z: torch.Tensor,
        occ_latent: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (xyz_feat, seg_feat) pre-out_layer 64^3 feature maps.

        When ``split_last_n > 0``, the shared trunk runs the shorter
        ``self.blocks`` chain and the two branches run their own
        ``self.xyz_branch`` / ``self.seg_branch`` blocks on top. When
        ``split_last_n == 0`` both returned tensors are the same
        (shared, backward compatible).
        """
        if self.occ_conditioned and occ_latent is not None:
            z = torch.cat([z, occ_latent], dim=1)
        h = self.input_layer(z)
        h = h.type(self.dtype)
        h = self.middle_block(h)
        for block in self.blocks:
            h = block(h)

        if self.xyz_branch is None:
            h_out = h.type(z.dtype)
            return h_out, h_out

        h_xyz = h
        for block in self.xyz_branch:
            h_xyz = block(h_xyz)
        h_seg = h
        for block in self.seg_branch:
            h_seg = block(h_seg)
        return h_xyz.type(z.dtype), h_seg.type(z.dtype)

    def xyz_from_features(self, feat: torch.Tensor) -> torch.Tensor:
        return self.out_layer(feat)

    def seg_mask_logits(
        self,
        feat: torch.Tensor,
        prompt_coords: torch.Tensor,
        active_coords: torch.Tensor,
        active_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Prompt-conditioned mask logits over supplied active voxels.

        Args:
            feat: [N, W, R, R, R] voxel features from decode_features.
            prompt_coords: [N, K, 3] long — K prompt voxel indices / sample.
            active_coords: [M, 3] long — active voxel coords (batch-concat).
            active_batch: [M] long — batch index for each active row.

        Returns:
            mask_logits: [N, K, M]. Entries where ``active_batch[m] != n`` are
                filled with -inf and must be ignored in the loss.
        """
        N, W = feat.shape[0], feat.shape[1]
        K = prompt_coords.shape[1]
        M = active_coords.shape[0]
        device = feat.device

        b_arange = torch.arange(N, device=device).unsqueeze(1).expand(N, K)
        prompt_feat = feat[
            b_arange,
            :,
            prompt_coords[..., 0],
            prompt_coords[..., 1],
            prompt_coords[..., 2],
        ]  # [N, K, W]

        active_feat = feat[
            active_batch,
            :,
            active_coords[:, 0],
            active_coords[:, 1],
            active_coords[:, 2],
        ]  # [M, W]

        prompt_feat_flat = prompt_feat.reshape(N * K, W)
        q_batch = torch.arange(N, device=device).unsqueeze(1).expand(N, K).reshape(-1)

        mask_logits = feat.new_full((N * K, M), float('-inf'))
        for n in range(N):
            pk_sel = (q_batch == n).nonzero(as_tuple=True)[0]
            am_sel = (active_batch == n).nonzero(as_tuple=True)[0]
            if pk_sel.numel() == 0 or am_sel.numel() == 0:
                continue
            pf = prompt_feat_flat[pk_sel]     # [K, W]
            af = active_feat[am_sel]          # [M_n, W]

            pf_e = pf.unsqueeze(1).expand(-1, af.shape[0], -1)
            af_e = af.unsqueeze(0).expand(pf.shape[0], -1, -1)
            pair = torch.cat([af_e, pf_e], dim=-1)

            h = self.seg_mlp(pair) + pair
            logit = self.seg_out(h).squeeze(-1)
            mask_logits[pk_sel.unsqueeze(1), am_sel.unsqueeze(0)] = logit.to(mask_logits.dtype)

        return mask_logits.view(N, K, M)

    def forward(
        self,
        z: torch.Tensor,
        occ_latent: Optional[torch.Tensor] = None,
        prompt_coords: Optional[torch.Tensor] = None,
        active_coords: Optional[torch.Tensor] = None,
        active_batch: Optional[torch.Tensor] = None,
    ):
        """Backward compatible: without prompt_coords, returns XYZ only."""
        feat_xyz, feat_seg = self.decode_features(z, occ_latent=occ_latent)
        xyz = self.xyz_from_features(feat_xyz)

        if prompt_coords is None:
            return xyz

        mask_logits = self.seg_mask_logits(
            feat_seg, prompt_coords, active_coords, active_batch,
        )
        return xyz, mask_logits
