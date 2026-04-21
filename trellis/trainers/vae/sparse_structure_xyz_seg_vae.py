"""XYZ + Segmentation Sparse Structure VAE trainer.

Extends ``SparseStructureXYZVaeTrainer`` with a prompt-conditioned
segmentation head, mirroring the design from
``SegSparseStructureVaeTrainer`` in meshy_part:

  - Encoder receives (occ, xyz) geometry + per-voxel part embeddings.
  - Decoder produces XYZ regression for every voxel AND prompt-conditioned
    mask logits over sparsely-sampled active voxels.
  - XYZ losses (L1/MSE + TV + KL) are unchanged; seg loss adds BCE+Dice
    on the prompt masks.

Hypersim samples with K=1 contribute a trivial-but-consistent seg signal;
partgen and multi-part Hypersim samples drive the real multi-part gradient.
"""

from typing import *
import collections
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
from easydict import EasyDict as edict

from .sparse_structure_xyz_vae import SparseStructureXYZVaeTrainer, tv_loss_3d
from ...utils.data_utils import cycle, ResumableSampler


class SparseStructureXYZSegVaeTrainer(SparseStructureXYZVaeTrainer):
    """XYZ VAE trainer with added prompt-conditioned seg loss.

    Args (beyond the parent XYZ trainer):
        lambda_seg: weight for the seg loss.
        seg_loss_type: 'bce', 'dice', or 'bce+dice'.
        num_prompts: K prompts per sample per step.
        max_active_per_sample: cap on active (occupied) voxels used in
            seg loss per sample.
    """

    def __init__(
        self,
        *args,
        lambda_seg: float = 1.0,
        seg_loss_type: str = 'bce+dice',
        num_prompts: int = 8,
        max_active_per_sample: int = 20000,
        i_val: Optional[int] = None,
        val_num_samples: int = 64,
        val_batch_size: int = 4,
        num_workers: Optional[int] = None,
        use_uncertainty_weighting: bool = False,
        **kwargs,
    ):
        # Stash num_workers before super().__init__ so our override of
        # prepare_dataloader (called from base.__init__) can read it.
        # The base's auto-formula ``os.cpu_count()/gpu_count`` picks ~96
        # per rank on a 384-core box -> 4-rank × 96 = 384 worker spawns
        # which takes many minutes and never reaches training steps.
        self._num_workers_override = num_workers
        super().__init__(*args, **kwargs)
        self.lambda_seg = lambda_seg
        self.seg_loss_type = seg_loss_type
        self.num_prompts = num_prompts
        self.max_active_per_sample = max_active_per_sample
        self.i_val = i_val
        self.val_num_samples = val_num_samples
        self.val_batch_size = val_batch_size
        self._val_dataset = None
        self.use_uncertainty_weighting = use_uncertainty_weighting

    def prepare_dataloader(self, **kwargs):
        """Override to cap num_workers so DataLoader spawn doesn't explode.

        The base formula ``os.cpu_count() / gpu_count`` can pick a triple-digit
        workers/rank on big boxes, causing multi-minute warm-up; use the
        ``num_workers`` config arg (default 8) instead.
        """
        num_workers = 8 if self._num_workers_override is None else int(self._num_workers_override)
        self.data_sampler = ResumableSampler(self.dataset, shuffle=True)
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=(num_workers > 0),
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)
        if self.is_master:
            print(f'[dataloader] num_workers_per_rank={num_workers}', flush=True)

    @property
    def _num_parts_max(self) -> int:
        enc = self.models['encoder']
        return int(getattr(enc, 'num_parts', None) or getattr(enc.module, 'num_parts'))

    def _sample_active_and_prompts(
        self,
        occ: torch.Tensor,
        count_per_vox: torch.Tensor,
        membership_dense: torch.Tensor,
    ):
        """Sample active voxels for seg loss + prompt voxels per sample.

        Args:
            occ: [N, 1, R, R, R] binary occupancy.
            count_per_vox: [N, R, R, R] # parts hitting each voxel.
            membership_dense: [N, K_max, R, R, R] bool part-membership bitmap.

        Returns:
            active_coords: [M, 3] all occupied voxel coords (sub-sampled
                per sample to max_active_per_sample).
            active_batch: [M] batch index for each row.
            prompt_coords: [N, K, 3] prompt voxel coords, drawn only from
                single-part voxels so the part id is unambiguous.
            prompt_part_id: [N, K] part id at each prompt.
            prompt_mask: [N, K] bool — False when no single-part voxel exists.
        """
        N = occ.shape[0]
        K = self.num_prompts
        device = occ.device

        active_coords_list = []
        active_batch_list = []
        prompt_coords = torch.zeros(N, K, 3, dtype=torch.long, device=device)
        prompt_part_id = torch.zeros(N, K, dtype=torch.long, device=device)
        prompt_mask = torch.zeros(N, K, dtype=torch.bool, device=device)

        for n in range(N):
            coords = torch.nonzero(occ[n, 0] > 0.5, as_tuple=False)
            if coords.numel() == 0:
                continue
            if coords.shape[0] > self.max_active_per_sample:
                idx = torch.randperm(coords.shape[0], device=device)[:self.max_active_per_sample]
                coords = coords[idx]
            active_coords_list.append(coords)
            active_batch_list.append(
                torch.full((coords.shape[0],), n, dtype=torch.long, device=device)
            )

            single = (occ[n, 0] > 0.5) & (count_per_vox[n] == 1)
            candidates = torch.nonzero(single, as_tuple=False)
            if candidates.shape[0] == 0:
                continue
            prompt_idx = torch.randint(0, candidates.shape[0], (K,), device=device)
            pcs = candidates[prompt_idx]
            mem_slice = membership_dense[n, :, pcs[:, 0], pcs[:, 1], pcs[:, 2]].long()
            pids = mem_slice.argmax(dim=0)
            prompt_coords[n] = pcs
            prompt_part_id[n] = pids
            prompt_mask[n] = True

        if len(active_coords_list) == 0:
            empty = torch.zeros(0, 3, dtype=torch.long, device=device)
            return (
                empty,
                torch.zeros(0, dtype=torch.long, device=device),
                prompt_coords, prompt_part_id, prompt_mask,
            )
        active_coords = torch.cat(active_coords_list, dim=0)
        active_batch = torch.cat(active_batch_list, dim=0)
        return active_coords, active_batch, prompt_coords, prompt_part_id, prompt_mask

    def _seg_loss(
        self,
        mask_logits: torch.Tensor,  # [N, K, M]
        gt: torch.Tensor,           # [N, K, M] float in {0, 1}
        valid: torch.Tensor,        # [N, K, M] bool
        prompt_mask: torch.Tensor,  # [N, K]
    ):
        out = {}
        if 'bce' in self.seg_loss_type:
            logits_full = mask_logits.masked_fill(~valid, 0.0)
            bce = F.binary_cross_entropy_with_logits(logits_full, gt, reduction='none')
            bce = (bce * valid.float()).sum() / valid.float().sum().clamp(min=1.0)
            out['bce'] = bce

        if 'dice' in self.seg_loss_type:
            probs = torch.sigmoid(mask_logits) * valid.float()
            gt_v = gt * valid.float()
            num = 2 * (probs * gt_v).sum(dim=-1) + 1.0
            den = probs.sum(dim=-1) + gt_v.sum(dim=-1) + 1.0
            dice = 1.0 - num / den
            weights = prompt_mask.float()
            dice = (dice * weights).sum() / weights.sum().clamp(min=1.0)
            out['dice'] = dice

        total = sum(out.values()) if out else mask_logits.sum() * 0.0
        out['total'] = total
        return out

    def training_losses(
        self,
        ss: torch.Tensor,
        occ: torch.Tensor,
        part_membership_coords: torch.Tensor,
        part_membership_part: torch.Tensor,
        part_membership_batch: torch.Tensor,
        num_parts: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[Dict, Dict]:
        """
        Args:
            ss:  [B, 3, R, R, R] XYZ volume (camera-MoGe space).
            occ: [B, 1, R, R, R] binary occupancy mask.
            part_membership_coords: [M, 3] long concatenated voxel coords.
            part_membership_part:   [M]    long part id.
            part_membership_batch:  [M]    long batch index.
        """
        N = ss.shape[0]
        R = ss.shape[-1]
        device = ss.device
        K_max = self._num_parts_max

        b_idx_all = part_membership_batch.to(device=device, dtype=torch.long)
        coords_all = part_membership_coords.to(device=device, dtype=torch.long)
        p_idx_all = part_membership_part.to(device=device, dtype=torch.long).clamp(0, K_max - 1)
        membership = (b_idx_all, coords_all, p_idx_all)

        z, mean, logvar = self.training_models['encoder'](
            ss.float(), occ.float(),
            part_membership=membership,
            sample_posterior=True, return_raw=True,
        )

        # Dense per-(sample, part) bitmap for GT lookup and multi-part counting.
        membership_dense = torch.zeros(N, K_max, R, R, R, dtype=torch.bool, device=device)
        membership_dense[b_idx_all, p_idx_all, coords_all[:, 0], coords_all[:, 1], coords_all[:, 2]] = True
        count_per_vox = membership_dense.sum(dim=1)  # [N, R, R, R]

        (active_coords, active_batch,
         prompt_coords, prompt_part_id, prompt_mask) = self._sample_active_and_prompts(
            occ, count_per_vox, membership_dense,
        )

        # Occ conditioning via frozen OCC encoder (optional).
        occ_latent = None
        if self.occ_encoder is not None:
            occ_latent = self._encode_occ(occ.float())

        if active_coords.numel() > 0:
            xyz_pred, mask_logits = self.training_models['decoder'](
                z,
                occ_latent=occ_latent,
                prompt_coords=prompt_coords,
                active_coords=active_coords,
                active_batch=active_batch,
            )
        else:
            xyz_pred = self.training_models['decoder'](z, occ_latent=occ_latent)
            mask_logits = None

        terms = edict(loss=0.0)

        # --- XYZ regression loss (masked, per-sample size reweight) ---
        gt_xyz = ss.float()
        mask = occ.float()  # [B,1,R,R,R]
        mask3 = mask.expand_as(xyz_pred)
        per_sample_denom = mask3.reshape(mask3.shape[0], -1).sum(dim=1).clamp_min(1.0)

        if self.size_reweight:
            B = ss.shape[0]
            diag = []
            for i in range(B):
                m_i = mask[i, 0] > 0.5
                if m_i.any():
                    c_i = torch.nonzero(m_i, as_tuple=False).float()
                    bbox = c_i.max(dim=0).values - c_i.min(dim=0).values
                    diag.append(bbox.norm().clamp_min(1.0))
                else:
                    diag.append(torch.tensor(1.0, device=device))
            diag = torch.stack(diag)
            weights = 1.0 / diag
            weights = weights / weights.sum() * weights.shape[0]
        else:
            weights = torch.ones(ss.shape[0], device=device)

        diff = (xyz_pred - gt_xyz) * mask3
        if self.loss_type == 'l1':
            per_sample = diff.abs().reshape(diff.shape[0], -1).sum(dim=1) / per_sample_denom
            terms['xyz_l1'] = (per_sample * weights).mean()
            xyz_recon = terms['xyz_l1']
        elif self.loss_type == 'mse':
            per_sample = (diff ** 2).reshape(diff.shape[0], -1).sum(dim=1) / per_sample_denom
            terms['xyz_mse'] = (per_sample * weights).mean()
            xyz_recon = terms['xyz_mse']
        else:
            raise ValueError(f'Invalid loss_type {self.loss_type}')

        if self.lambda_tv > 0:
            terms['xyz_tv'] = tv_loss_3d(xyz_pred)
            xyz_tv_term = self.lambda_tv * terms['xyz_tv']
        else:
            xyz_tv_term = torch.zeros((), device=device)

        # --- KL regularization ---
        terms['kl'] = 0.5 * torch.mean(mean.pow(2) + logvar.exp() - logvar - 1)
        kl_term = self.lambda_kl * terms['kl']

        # --- Seg loss (prompt-conditioned BCE/Dice on active voxels) ---
        if mask_logits is not None:
            N_, K_, M_ = mask_logits.shape
            n_ix = torch.arange(N_, device=device).view(N_, 1, 1).expand(N_, K_, M_)
            p_ix = prompt_part_id.view(N_, K_, 1).expand(N_, K_, M_)
            v0 = active_coords[:, 0].view(1, 1, M_).expand(N_, K_, M_)
            v1 = active_coords[:, 1].view(1, 1, M_).expand(N_, K_, M_)
            v2 = active_coords[:, 2].view(1, 1, M_).expand(N_, K_, M_)
            gt = membership_dense[n_ix, p_ix, v0, v1, v2].to(mask_logits.dtype)
            valid = (active_batch.view(1, 1, M_) == n_ix) & prompt_mask.view(N_, K_, 1)

            seg_terms = self._seg_loss(mask_logits, gt, valid, prompt_mask)
            for k, v in seg_terms.items():
                if k == 'total':
                    continue
                terms[f'seg_{k}'] = v
            terms['seg_total'] = seg_terms['total']
            seg_task = seg_terms['total']
        else:
            terms['seg_total'] = torch.zeros((), device=device)
            seg_task = terms['seg_total']

        # --- Combine: fixed weights (default) vs Kendall uncertainty weighting ---
        if self.use_uncertainty_weighting:
            enc = self.training_models['encoder']
            enc_core = enc.module if hasattr(enc, 'module') else enc
            log_var_xyz = enc_core.log_var_xyz
            log_var_seg = enc_core.log_var_seg

            xyz_task = self.lambda_xyz * xyz_recon + xyz_tv_term
            loss_xyz = xyz_task * torch.exp(-log_var_xyz).squeeze() + log_var_xyz.squeeze()
            loss_seg = (self.lambda_seg * seg_task) * torch.exp(-log_var_seg).squeeze() + log_var_seg.squeeze()
            terms['loss'] = loss_xyz + loss_seg + kl_term
            # Expose for logging (detached).
            terms['log_var_xyz'] = log_var_xyz.squeeze().detach()
            terms['log_var_seg'] = log_var_seg.squeeze().detach()
        else:
            terms['loss'] = (
                self.lambda_xyz * xyz_recon
                + xyz_tv_term
                + kl_term
                + self.lambda_seg * seg_task
            )

        return terms, {}

    # ---- Validation ----
    #
    # Val set is the first 150 held-out Hypersim cases (see HypersimXYZ
    # ``split='val'``). Runs every ``i_val`` steps, master-only, metrics
    # logged to TensorBoard under ``val/*``.

    def _get_val_dataset(self):
        if self._val_dataset is None:
            ds = self.dataset
            kwargs = dict(
                roots='unused',
                resolution=ds.resolution,
                min_occupied=ds.min_occupied,
                num_parts_max=ds.num_parts_max,
                index_path=ds.index_path,
                partgen_root=ds.partgen_root,
                partgen_ratio=0.0,
                split='val',
                val_cases=ds.val_cases,
                test_cases=ds.test_cases,
            )
            self._val_dataset = type(ds)(**kwargs)
        return self._val_dataset

    @torch.no_grad()
    def run_validation(self) -> Dict[str, float]:
        assert self.is_master
        ds = self._get_val_dataset()
        loader = DataLoader(
            ds,
            batch_size=self.val_batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=ds.collate_fn if hasattr(ds, 'collate_fn') else None,
        )

        was_training = {k: m.training for k, m in self.models.items()}
        for m in self.models.values():
            m.eval()
        # Bypass DDP wrappers so eval doesn't trigger cross-rank sync.
        saved_training_models = self.training_models
        self.training_models = self.models

        agg = collections.defaultdict(list)
        seen = 0
        try:
            for data in loader:
                if seen >= self.val_num_samples:
                    break
                ss = data['ss'].cuda()
                occ = data['occ'].cuda()
                pmc = data['part_membership_coords'].cuda()
                pmp = data['part_membership_part'].cuda()
                pmb = data['part_membership_batch'].cuda()

                terms, _ = self.training_losses(
                    ss=ss, occ=occ,
                    part_membership_coords=pmc,
                    part_membership_part=pmp,
                    part_membership_batch=pmb,
                )
                for k, v in terms.items():
                    if isinstance(v, torch.Tensor) and v.ndim == 0:
                        agg[f'loss_{k}'].append(float(v.item()))

                # Deterministic recompute to score mask IoU.
                N = ss.shape[0]
                R = ss.shape[-1]
                device = ss.device
                K_max = self._num_parts_max

                z = self.models['encoder'](
                    ss.float(), occ.float(),
                    part_membership=(pmb, pmc, pmp), sample_posterior=False,
                )
                membership_dense = torch.zeros(
                    N, K_max, R, R, R, dtype=torch.bool, device=device,
                )
                membership_dense[pmb, pmp.clamp(0, K_max - 1),
                                 pmc[:, 0], pmc[:, 1], pmc[:, 2]] = True
                count_per_vox = membership_dense.sum(dim=1)

                (active_coords, active_batch, prompt_coords,
                 prompt_part_id, prompt_mask) = self._sample_active_and_prompts(
                    occ, count_per_vox, membership_dense,
                )

                occ_latent = None
                if self.occ_encoder is not None:
                    occ_latent = self._encode_occ(occ.float())
                if active_coords.numel() > 0:
                    _, mask_logits = self.models['decoder'](
                        z,
                        occ_latent=occ_latent,
                        prompt_coords=prompt_coords,
                        active_coords=active_coords,
                        active_batch=active_batch,
                    )
                else:
                    mask_logits = None

                if mask_logits is not None:
                    N_, K_, M_ = mask_logits.shape
                    n_ix = torch.arange(N_, device=device).view(N_, 1, 1).expand(N_, K_, M_)
                    p_ix = prompt_part_id.view(N_, K_, 1).expand(N_, K_, M_)
                    v0 = active_coords[:, 0].view(1, 1, M_).expand(N_, K_, M_)
                    v1 = active_coords[:, 1].view(1, 1, M_).expand(N_, K_, M_)
                    v2 = active_coords[:, 2].view(1, 1, M_).expand(N_, K_, M_)
                    gt = membership_dense[n_ix, p_ix, v0, v1, v2]
                    valid = (active_batch.view(1, 1, M_) == n_ix) & prompt_mask.view(N_, K_, 1)
                    pred_m = (mask_logits > 0) & valid
                    gt_v = gt & valid
                    inter = (pred_m & gt_v).sum(dim=-1).float()
                    union = (pred_m | gt_v).sum(dim=-1).clamp(min=1).float()
                    iou = inter / union
                    for n in range(N_):
                        for k in range(K_):
                            if prompt_mask[n, k]:
                                agg['mask_iou'].append(float(iou[n, k].item()))

                seen += N
        finally:
            self.training_models = saved_training_models
            for k, m in self.models.items():
                m.train(was_training[k])

        return {k: float(np.mean(v)) for k, v in agg.items() if len(v) > 0}

    def run_step(self, data_list):
        step_log = super().run_step(data_list)
        # base.run() increments self.step AFTER run_step returns, so hook
        # at the post-increment boundary to align with i_save / i_sample.
        next_step = self.step + 1
        if (
            self.i_val is not None
            and self.i_val > 0
            and next_step > 0
            and next_step % self.i_val == 0
        ):
            if self.is_master:
                metrics = self.run_validation()
                for k, v in metrics.items():
                    self.writer.add_scalar(f'val/{k}', v, next_step)
                if metrics:
                    print(
                        f'[Validation @ step {next_step}] '
                        + ', '.join(f'{k}={v:.4f}' for k, v in metrics.items()),
                        flush=True,
                    )
            if self.world_size > 1:
                dist.barrier()
        return step_log

    @torch.no_grad()
    def run_snapshot(
        self,
        num_samples: int,
        batch_size: int,
        verbose: bool = False,
    ) -> Dict:
        import copy
        from torch.utils.data import DataLoader
        dataloader = DataLoader(
            copy.deepcopy(self.dataset),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
        )

        gts, recons = [], []
        collected = 0
        for data in dataloader:
            args = {k: v.cuda() if isinstance(v, torch.Tensor) else v
                    for k, v in data.items()}
            membership = (
                args['part_membership_batch'],
                args['part_membership_coords'],
                args['part_membership_part'],
            )
            z = self.models['encoder'](
                args['ss'].float(), args['occ'].float(),
                part_membership=membership, sample_posterior=False,
            )
            occ_latent = None
            if self.occ_encoder is not None:
                occ_latent = self._encode_occ(args['occ'].float())
            recon = self.models['decoder'](z, occ_latent=occ_latent)
            gts.append(args['ss'])
            recons.append(recon)
            collected += args['ss'].shape[0]
            if collected >= num_samples:
                break

        return {
            'gt': {'value': torch.cat(gts, dim=0)[:num_samples], 'type': 'sample'},
            'recon': {'value': torch.cat(recons, dim=0)[:num_samples], 'type': 'sample'},
        }
