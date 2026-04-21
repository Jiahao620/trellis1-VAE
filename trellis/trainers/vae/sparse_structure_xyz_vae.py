"""XYZ Sparse Structure VAE trainer.

Follows the design from the ``partgen-vae`` branch:
  - Masked L1/MSE loss on XYZ at occupied voxels only
  - Per-sample size reweight (1/bbox_diag) so small parts aren't drowned out
  - TV smoothness loss on predicted XYZ volume
  - KL regularization
  - Optional occ-conditioned decoder via frozen OCC encoder

Adapted for camera-MoGe space XYZ (no clamp in OutputHead).
"""

from typing import *
import os
import copy
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from easydict import EasyDict as edict

from ..basic import BasicTrainer


def tv_loss_3d(x):
    dx = (x[:, :, 1:, :, :] - x[:, :, :-1, :, :]).abs()
    dy = (x[:, :, :, 1:, :] - x[:, :, :, :-1, :]).abs()
    dz = (x[:, :, :, :, 1:] - x[:, :, :, :, :-1]).abs()
    return dx.mean() + dy.mean() + dz.mean()


class SparseStructureXYZVaeTrainer(BasicTrainer):
    """XYZ-regression VAE trainer (camera-MoGe space XYZ).

    Args:
        loss_type (str): Loss type for XYZ — 'l1' or 'mse'.
        lambda_kl (float): KL regularizer weight.
        lambda_xyz (float): XYZ recon loss weight.
        lambda_tv (float): Total-variation smoothness weight.
        size_reweight (bool): If True, small parts get higher weight (1/bbox_diag).
        occ_encoder_ckpt (str): Path to a pretrained OCC encoder for
            occ conditioning at the decoder bottleneck.
    """

    def __init__(
        self,
        *args,
        loss_type: str = 'l1',
        lambda_kl: float = 1e-3,
        lambda_xyz: float = 1.0,
        lambda_tv: float = 0.01,
        size_reweight: bool = True,
        occ_encoder_ckpt: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.loss_type = loss_type
        self.lambda_kl = lambda_kl
        self.lambda_xyz = lambda_xyz
        self.lambda_tv = lambda_tv
        self.size_reweight = size_reweight

        self.occ_encoder = None
        if occ_encoder_ckpt and os.path.exists(occ_encoder_ckpt):
            from ...models.sparse_structure_vae import SparseStructureEncoder
            self.occ_encoder = SparseStructureEncoder(
                in_channels=1, latent_channels=8, num_res_blocks=2,
                num_res_blocks_middle=2, channels=[32, 128, 512],
            ).cuda().eval()
            state = torch.load(occ_encoder_ckpt, map_location='cpu')
            if isinstance(state, dict) and 'state_dict' in state:
                state = state['state_dict']
            self.occ_encoder.load_state_dict(state)
            for p in self.occ_encoder.parameters():
                p.requires_grad = False
            print(f'[OCC] Loaded frozen OCC encoder from {occ_encoder_ckpt}')

    @torch.no_grad()
    def _encode_occ(self, occ: torch.Tensor) -> torch.Tensor:
        """occ: [B,1,64,64,64] → occ_latent [B,8,16,16,16]"""
        return self.occ_encoder(occ, sample_posterior=False)

    def training_losses(
        self,
        ss: torch.Tensor,
        occ: torch.Tensor = None,
        **kwargs,
    ) -> Tuple[Dict, Dict]:
        """
        Args:
            ss:  [B, 3, H, W, D] XYZ volume (camera-MoGe space, 0 at empty voxels)
            occ: [B, 1, H, W, D] binary occupancy mask (optional; derived from ss if None)
        """
        z, mean, logvar = self.training_models['encoder'](
            ss.float(), sample_posterior=True, return_raw=True,
        )

        # Occ conditioning at decoder bottleneck
        occ_latent = None
        if self.occ_encoder is not None and occ is not None:
            occ_latent = self._encode_occ(occ)

        xyz_pred = self.training_models['decoder'](z, occ_latent=occ_latent)  # [B,3,H,W,D]
        gt_xyz = ss.float()

        # Occupancy mask: prefer GT occ, else derive from xyz magnitude
        if occ is not None:
            mask = occ.float()  # [B,1,H,W,D]
        else:
            mask = (ss.abs().sum(dim=1, keepdim=True) > 1e-6).float()
        mask3 = mask.expand_as(xyz_pred)
        per_sample_denom = mask3.reshape(mask3.shape[0], -1).sum(dim=1).clamp_min(1.0)

        # Per-sample size reweight (1 / bbox_diag in voxel units)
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
                    diag.append(torch.tensor(1.0, device=ss.device))
            diag = torch.stack(diag)
            weights = 1.0 / diag
            weights = weights / weights.sum() * weights.shape[0]  # mean = 1
        else:
            weights = torch.ones(ss.shape[0], device=ss.device)

        terms = edict(loss=0.0)

        diff = (xyz_pred - gt_xyz) * mask3
        if self.loss_type == 'l1':
            per_sample = diff.abs().reshape(diff.shape[0], -1).sum(dim=1) / per_sample_denom
            terms['xyz_l1'] = (per_sample * weights).mean()
            terms['loss'] = terms['loss'] + self.lambda_xyz * terms['xyz_l1']
        elif self.loss_type == 'mse':
            per_sample = (diff ** 2).reshape(diff.shape[0], -1).sum(dim=1) / per_sample_denom
            terms['xyz_mse'] = (per_sample * weights).mean()
            terms['loss'] = terms['loss'] + self.lambda_xyz * terms['xyz_mse']
        else:
            raise ValueError(f'Invalid loss_type {self.loss_type}')

        # TV smoothness
        if self.lambda_tv > 0:
            terms['xyz_tv'] = tv_loss_3d(xyz_pred)
            terms['loss'] = terms['loss'] + self.lambda_tv * terms['xyz_tv']

        # KL regularization
        terms['kl'] = 0.5 * torch.mean(mean.pow(2) + logvar.exp() - logvar - 1)
        terms['loss'] = terms['loss'] + self.lambda_kl * terms['kl']

        return terms, {}

    @torch.no_grad()
    def snapshot(self, suffix=None, num_samples=16, batch_size=1, verbose=False):
        super().snapshot(suffix=suffix, num_samples=num_samples,
                         batch_size=batch_size, verbose=verbose)

    @torch.no_grad()
    def run_snapshot(
        self,
        num_samples: int,
        batch_size: int,
        verbose: bool = False,
    ) -> Dict:
        dataloader = DataLoader(
            copy.deepcopy(self.dataset),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
        )
        data_iter = iter(dataloader)

        gts, recons = [], []
        collected = 0
        for data in data_iter:
            args = {k: v.cuda() if isinstance(v, torch.Tensor) else v
                    for k, v in data.items()}
            z = self.models['encoder'](args['ss'].float(), sample_posterior=False)
            occ_latent = None
            if self.occ_encoder is not None and 'occ' in args:
                occ_latent = self._encode_occ(args['occ'])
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
