from typing import *
import os
import copy
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from easydict import EasyDict as edict

from ..basic import BasicTrainer


class SparseStructureVaeTrainer(BasicTrainer):
    """
    Trainer for Sparse Structure VAE.
    
    Args:
        models (dict[str, nn.Module]): Models to train.
        dataset (torch.utils.data.Dataset): Dataset.
        output_dir (str): Output directory.
        load_dir (str): Load directory.
        step (int): Step to load.
        batch_size (int): Batch size.
        batch_size_per_gpu (int): Batch size per GPU. If specified, batch_size will be ignored.
        batch_split (int): Split batch with gradient accumulation.
        max_steps (int): Max steps.
        optimizer (dict): Optimizer config.
        lr_scheduler (dict): Learning rate scheduler config.
        elastic (dict): Elastic memory management config.
        grad_clip (float or dict): Gradient clip config.
        ema_rate (float or list): Exponential moving average rates.
        fp16_mode (str): FP16 mode.
            - None: No FP16.
            - 'inflat_all': Hold a inflated fp32 master param for all params.
            - 'amp': Automatic mixed precision.
        fp16_scale_growth (float): Scale growth for FP16 gradient backpropagation.
        finetune_ckpt (dict): Finetune checkpoint.
        log_param_stats (bool): Log parameter stats.
        i_print (int): Print interval.
        i_log (int): Log interval.
        i_sample (int): Sample interval.
        i_save (int): Save interval.
        i_ddpcheck (int): DDP check interval.
        
        loss_type (str): Loss type. 'bce' for binary cross entropy, 'l1' for L1 loss, 'dice' for Dice loss.
        lambda_kl (float): KL divergence loss weight.
    """
    
    def __init__(
        self,
        *args,
        loss_type='bce',
        lambda_kl=1e-6,
        occ_encoder_ckpt=None,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.loss_type = loss_type
        self.lambda_kl = lambda_kl

        self.xyz_loss_type="l1"
        self.lambda_xyz = 1.0
        self.lambda_tv = 0.01

        # Load frozen occ encoder for occ-conditioned decoding
        self.occ_encoder = None
        if occ_encoder_ckpt and os.path.exists(occ_encoder_ckpt):
            from ...models.sparse_structure_vae import SparseStructureEncoder
            self.occ_encoder = SparseStructureEncoder(
                in_channels=1, latent_channels=8, num_res_blocks=2,
                num_res_blocks_middle=2, channels=[32, 128, 512],
            ).cuda().eval()
            state = torch.load(occ_encoder_ckpt, map_location='cpu', weights_only=True)
            self.occ_encoder.load_state_dict(state)
            for p in self.occ_encoder.parameters():
                p.requires_grad = False
            print(f'[OCC] Loaded frozen occ encoder from {occ_encoder_ckpt}')
    
    def training_losses_old(
        self,
        ss: torch.Tensor,
        **kwargs
    ) -> Tuple[Dict, Dict]:
        """
        Compute training losses.

        Args:
            ss: The [N x 1 x H x W x D] tensor of binary sparse structure.

        Returns:
            a dict with the key "loss" containing a scalar tensor.
            may also contain other keys for different terms.
        """
        z, mean, logvar = self.training_models['encoder'](ss.float(), sample_posterior=True, return_raw=True)
        pred = self.training_models['decoder'](z)

        logits = pred[:, 0:1]    # binary logit
        xyz_pred   = pred[:, 1:4]    # xyz regression

        gt_mask = ss[:,0:1,...] # [B,1,RES,RES,RES]
        gt_xyz = ss[:,1:4,...]

        terms = edict(loss=0.0)

        

        

        if self.loss_type == 'bce':
            terms["bce"] = F.binary_cross_entropy_with_logits(logits, gt_mask.float(), reduction='mean')
            terms["loss"] = terms["loss"] + terms["bce"]
        elif self.loss_type == 'l1':
            terms["l1"] = F.l1_loss(F.sigmoid(logits), gt_mask.float(), reduction='mean')
            terms["loss"] = terms["loss"] + terms["l1"]
        elif self.loss_type == 'dice':
            logits = F.sigmoid(logits)
            terms["dice"] = 1 - (2 * (logits * gt_mask.float()).sum() + 1) / (logits.sum() + gt_mask.float().sum() + 1)
            terms["loss"] = terms["loss"] + terms["dice"]
        else:
            raise ValueError(f'Invalid loss type {self.loss_type}')

        # 

        # print('>-'*20)
        
        if self.xyz_loss_type == "l1":
            terms["xyz_l1"] = F.l1_loss(
                xyz_pred,
                gt_xyz,
                reduction="mean"
            )
            terms["loss"] = terms["loss"] + 10*terms["xyz_l1"]
        elif self.xyz_loss_type == "mse":
            terms["xyz_mse"] = F.mse_loss(
                xyz_pred,
                gt_xyz,
                reduction="mean"
            )
            terms["loss"] = terms["loss"] + terms["xyz_mse"]
        else:
            raise ValueError(f"Invalid xyz_loss_type {self.xyz_loss_type}")

        terms["kl"] = 0.5 * torch.mean(mean.pow(2) + logvar.exp() - logvar - 1)
        terms["loss"] = terms["loss"] + self.lambda_kl * terms["kl"]
            
        return terms, {}

    def training_losses_oxyz(self, ss: torch.Tensor, **kwargs):
        z, mean, logvar = self.training_models['encoder'](
            ss.float(), sample_posterior=True, return_raw=True
        )
        pred = self.training_models['decoder'](z)

        logits   = pred[:, 0:1]      # [B,1,H,W,D]

        terms = edict(loss=0.0)

        # ---- mask loss ----
        if self.loss_type == 'bce':
            terms["bce"] = F.binary_cross_entropy_with_logits(logits, gt_mask, reduction='mean')
            terms["loss"] += terms["bce"]
        elif self.loss_type == 'l1':
            terms["l1"] = F.l1_loss(torch.sigmoid(logits), gt_mask, reduction='mean')
            terms["loss"] += terms["l1"]
        elif self.loss_type == 'dice':
            logits = F.sigmoid(logits)
            terms["dice"] = 1 - (2 * (logits * ss.float()).sum() + 1) / (logits.sum() + ss.float().sum() + 1)
            terms["loss"] = terms["loss"] + terms["dice"]
        else:
            raise ValueError(f'Invalid loss type {self.loss_type}')


        xyz_pred = pred[:, 1:4]      # [B,3,H,W,D]

        gt_mask = ss[:, 0:1].float()
        gt_xyz  = ss[:, 1:4].float()

        # ---- masked xyz loss ----
        mask = (gt_mask > 0.5).float()
        mask3 = mask.expand_as(xyz_pred)

        diff = (xyz_pred - gt_xyz) * mask3
        denom = mask3.sum().clamp_min(1.0)

        terms["xyz_tv"] = tv_loss_3d(xyz_pred)
        terms["loss"] += self.lambda_tv * terms["xyz_tv"]

        if self.xyz_loss_type == "l1":
            terms["xyz_l1"] = diff.abs().sum() / denom
            terms["loss"] += self.lambda_xyz * terms["xyz_l1"]
        elif self.xyz_loss_type == "mse":
            terms["xyz_mse"] = (diff ** 2).sum() / denom
            terms["loss"] += self.lambda_xyz * terms["xyz_mse"]
        else:
            raise ValueError(f"Invalid xyz_loss_type {self.xyz_loss_type}")

        # ---- KL ----
        terms["kl"] = 0.5 * torch.mean(mean.pow(2) + logvar.exp() - logvar - 1)
        terms["loss"] += self.lambda_kl * terms["kl"]

        return terms, {}

    @torch.no_grad()
    def _encode_occ(self, occ: torch.Tensor):
        """Encode GT occ with frozen occ encoder. occ: [B,1,64,64,64]."""
        occ_latent = self.occ_encoder(occ, sample_posterior=False)  # [B,8,16,16,16]
        return occ_latent

    def training_losses(self, ss: torch.Tensor, occ: torch.Tensor = None, **kwargs):
        z, mean, logvar = self.training_models['encoder'](
            ss.float(), sample_posterior=True, return_raw=True
        )

        # Occ conditioning: use GT occ from dataloader
        occ_latent = None
        if self.occ_encoder is not None and occ is not None:
            occ_latent = self._encode_occ(occ)

        pred = self.training_models['decoder'](z, occ_latent=occ_latent)

        terms = edict(loss=0.0)

        xyz_pred = pred      # [B,3,H,W,D]
        gt_xyz  = ss.float()

        # ---- occupancy mask: use GT occ if available, else derive from xyz ----
        if occ is not None:
            mask = occ  # [B,1,H,W,D]
        else:
            mask = (ss.abs().sum(dim=1, keepdim=True) > 0.001).float()
        mask3 = mask.expand_as(xyz_pred)

        # ---- per-sample size reweight: small parts get higher weight ----
        B = ss.shape[0]
        diag = []
        for i in range(B):
            occ_mask_i = mask[i, 0] > 0.5  # [H,W,D]
            if occ_mask_i.any():
                coords_i = torch.nonzero(occ_mask_i, as_tuple=False).float()  # [N,3]
                bbox_min = coords_i.min(dim=0).values
                bbox_max = coords_i.max(dim=0).values
                diag.append((bbox_max - bbox_min).norm().clamp_min(1.0))
            else:
                diag.append(torch.tensor(1.0, device=ss.device))
        diag = torch.stack(diag)  # [B], bounding box diagonal in voxel units
        weights = 1.0 / diag
        weights = weights / weights.sum() * weights.shape[0]  # normalize so mean = 1

        # ---- per-sample masked xyz loss ----
        diff = (xyz_pred - gt_xyz) * mask3
        per_sample_denom = mask3.reshape(mask3.shape[0], -1).sum(dim=1).clamp_min(1.0)  # [B]

        if self.xyz_loss_type == "l1":
            per_sample_l1 = diff.abs().reshape(diff.shape[0], -1).sum(dim=1) / per_sample_denom
            terms["xyz_l1"] = (per_sample_l1 * weights).mean()
            terms["loss"] += self.lambda_xyz * terms["xyz_l1"]
        elif self.xyz_loss_type == "mse":
            per_sample_mse = (diff ** 2).reshape(diff.shape[0], -1).sum(dim=1) / per_sample_denom
            terms["xyz_mse"] = (per_sample_mse * weights).mean()
            terms["loss"] += self.lambda_xyz * terms["xyz_mse"]
        else:
            raise ValueError(f"Invalid xyz_loss_type {self.xyz_loss_type}")

        terms["xyz_tv"] = tv_loss_3d(xyz_pred)
        terms["loss"] += self.lambda_tv * terms["xyz_tv"]

        # ---- KL ----
        terms["kl"] = 0.5 * torch.mean(mean.pow(2) + logvar.exp() - logvar - 1)
        terms["loss"] += self.lambda_kl * terms["kl"]

        return terms, {}

    @torch.no_grad()
    def snapshot(self, suffix=None, num_samples=64, batch_size=1, verbose=False):
        super().snapshot(suffix=suffix, num_samples=num_samples, batch_size=batch_size, verbose=verbose)
    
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

        # inference
        gts = []
        recons = []
        collected = 0
        for data in data_iter:
            args = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in data.items()}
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

        sample_dict = {
            'gt': {'value': torch.cat(gts, dim=0)[:num_samples], 'type': 'sample'},
            'recon': {'value': torch.cat(recons, dim=0)[:num_samples], 'type': 'sample'},
        }
        return sample_dict


def tv_loss_3d(x):
    dx = (x[:, :, 1:, :, :] - x[:, :, :-1, :, :]).abs()
    dy = (x[:, :, :, 1:, :] - x[:, :, :, :-1, :]).abs()
    dz = (x[:, :, :, :, 1:] - x[:, :, :, :, :-1]).abs()
    return dx.mean() + dy.mean() + dz.mean()