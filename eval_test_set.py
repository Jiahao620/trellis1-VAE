"""Evaluate XYZ+Seg VAE checkpoints on the Hypersim test split (non-EMA).

Loads ``encoder_step*.pt`` / ``decoder_step*.pt`` (raw weights) for the
given steps, reconstructs the encoder/decoder from the training
output_dir's ``config.json`` (identical architecture), and reports test
metrics for each step.

Metrics:
  - xyz_l1  (masked L1 on occupied voxels, size-reweighted per sample)
  - xyz_tv  (total variation smoothness of predicted XYZ volume)
  - kl      (posterior divergence from N(0, I))
  - seg_bce, seg_dice, seg_total (prompt-conditioned mask loss)
  - mask_iou (IoU of predicted mask vs GT, per valid prompt)

Usage::

    CUDA_VISIBLE_DEVICES=0 python eval_test_set.py \\
        --output_dir outputs/ss_dense_xyz_seg_v2_split_cosine_vaeidx \\
        --steps 20000 30000
"""

import argparse
import collections
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from trellis.datasets import HypersimXYZ
from trellis.models import (
    XYZSegSparseStructureEncoder,
    XYZSparseStructureSegDecoder,
)
from trellis.models.sparse_structure_vae import SparseStructureEncoder


def tv_loss_3d(x):
    dx = (x[:, :, 1:, :, :] - x[:, :, :-1, :, :]).abs()
    dy = (x[:, :, :, 1:, :] - x[:, :, :, :-1, :]).abs()
    dz = (x[:, :, :, :, 1:] - x[:, :, :, :, :-1]).abs()
    return dx.mean() + dy.mean() + dz.mean()


def sample_active_and_prompts(
    occ, count_per_vox, membership_dense,
    num_prompts=8, max_active_per_sample=20000,
):
    N = occ.shape[0]
    K = num_prompts
    device = occ.device

    active_list, batch_list = [], []
    prompt_coords = torch.zeros(N, K, 3, dtype=torch.long, device=device)
    prompt_part_id = torch.zeros(N, K, dtype=torch.long, device=device)
    prompt_mask = torch.zeros(N, K, dtype=torch.bool, device=device)

    for n in range(N):
        coords = torch.nonzero(occ[n, 0] > 0.5, as_tuple=False)
        if coords.numel() == 0:
            continue
        if coords.shape[0] > max_active_per_sample:
            idx = torch.randperm(coords.shape[0], device=device)[:max_active_per_sample]
            coords = coords[idx]
        active_list.append(coords)
        batch_list.append(torch.full((coords.shape[0],), n, dtype=torch.long, device=device))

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

    if not active_list:
        empty = torch.zeros(0, 3, dtype=torch.long, device=device)
        return (
            empty, torch.zeros(0, dtype=torch.long, device=device),
            prompt_coords, prompt_part_id, prompt_mask,
        )
    return (
        torch.cat(active_list, dim=0),
        torch.cat(batch_list, dim=0),
        prompt_coords, prompt_part_id, prompt_mask,
    )


def seg_loss(mask_logits, gt, valid, prompt_mask, seg_loss_type='bce+dice'):
    out = {}
    if 'bce' in seg_loss_type:
        logits_full = mask_logits.masked_fill(~valid, 0.0)
        bce = F.binary_cross_entropy_with_logits(logits_full, gt, reduction='none')
        out['bce'] = (bce * valid.float()).sum() / valid.float().sum().clamp(min=1.0)
    if 'dice' in seg_loss_type:
        probs = torch.sigmoid(mask_logits) * valid.float()
        gt_v = gt * valid.float()
        num = 2 * (probs * gt_v).sum(dim=-1) + 1.0
        den = probs.sum(dim=-1) + gt_v.sum(dim=-1) + 1.0
        dice = 1.0 - num / den
        w = prompt_mask.float()
        out['dice'] = (dice * w).sum() / w.sum().clamp(min=1.0)
    out['total'] = sum(out.values())
    return out


def load_state(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    return state


@torch.no_grad()
def eval_step(cfg, output_dir, step, device, tcfg):
    enc_ckpt = output_dir / 'ckpts' / f'encoder_step{step:07d}.pt'
    dec_ckpt = output_dir / 'ckpts' / f'decoder_step{step:07d}.pt'
    assert enc_ckpt.exists(), enc_ckpt
    assert dec_ckpt.exists(), dec_ckpt

    enc_args = dict(cfg['models']['encoder']['args'])
    dec_args = dict(cfg['models']['decoder']['args'])
    enc_args['use_fp16'] = False  # eval in fp32 for stability
    dec_args['use_fp16'] = False

    enc = XYZSegSparseStructureEncoder(**enc_args).to(device).eval()
    dec = XYZSparseStructureSegDecoder(**dec_args).to(device).eval()
    enc.load_state_dict(load_state(enc_ckpt, device))
    dec.load_state_dict(load_state(dec_ckpt, device))

    occ_ckpt_path = tcfg.get('occ_encoder_ckpt')
    occ_enc = None
    if occ_ckpt_path and os.path.exists(occ_ckpt_path):
        occ_enc = SparseStructureEncoder(
            in_channels=1, latent_channels=8, num_res_blocks=2,
            num_res_blocks_middle=2, channels=[32, 128, 512],
        ).to(device).eval()
        occ_enc.load_state_dict(load_state(occ_ckpt_path, device))

    ds_args = dict(cfg['dataset']['args'])
    ds_args['split'] = 'test'
    ds_args['partgen_ratio'] = 0.0
    ds_args.setdefault('roots', 'unused')
    ds = HypersimXYZ(**ds_args)
    print(f'  test set: {len(ds)} samples, '
          f'{len({s["case"] for s in ds.hypersim_samples})} unique cases',
          flush=True)
    loader = DataLoader(
        ds, batch_size=4, shuffle=False, num_workers=4,
        collate_fn=ds.collate_fn,
    )

    K_max = enc.num_parts
    num_prompts = tcfg.get('num_prompts', 8)
    max_active = tcfg.get('max_active_per_sample', 20000)
    size_reweight = tcfg.get('size_reweight', True)
    loss_type = tcfg.get('loss_type', 'l1')
    seg_type = tcfg.get('seg_loss_type', 'bce+dice')

    agg = collections.defaultdict(list)
    torch.manual_seed(0)

    for bi, data in enumerate(loader):
        ss = data['ss'].to(device).float()
        occ = data['occ'].to(device).float()
        pmc = data['part_membership_coords'].to(device).long()
        pmp = data['part_membership_part'].to(device).long().clamp(0, K_max - 1)
        pmb = data['part_membership_batch'].to(device).long()

        z, mean, logvar = enc(
            ss, occ, part_membership=(pmb, pmc, pmp),
            sample_posterior=False, return_raw=True,
        )

        N = ss.shape[0]; R = ss.shape[-1]
        membership_dense = torch.zeros(N, K_max, R, R, R, dtype=torch.bool, device=device)
        membership_dense[pmb, pmp, pmc[:, 0], pmc[:, 1], pmc[:, 2]] = True
        count_per_vox = membership_dense.sum(dim=1)

        active_coords, active_batch, prompt_coords, prompt_part_id, prompt_mask = (
            sample_active_and_prompts(
                occ, count_per_vox, membership_dense,
                num_prompts=num_prompts, max_active_per_sample=max_active,
            )
        )

        occ_latent = None
        if occ_enc is not None:
            occ_latent = occ_enc(occ, sample_posterior=False)

        if active_coords.numel() > 0:
            xyz_pred, mask_logits = dec(
                z, occ_latent=occ_latent,
                prompt_coords=prompt_coords, active_coords=active_coords,
                active_batch=active_batch,
            )
        else:
            xyz_pred = dec(z, occ_latent=occ_latent)
            mask_logits = None

        mask = occ
        mask3 = mask.expand_as(xyz_pred)
        per_denom = mask3.reshape(N, -1).sum(dim=1).clamp_min(1.0)
        if size_reweight:
            diag = []
            for i in range(N):
                m_i = mask[i, 0] > 0.5
                if m_i.any():
                    c = torch.nonzero(m_i, as_tuple=False).float()
                    diag.append((c.max(0).values - c.min(0).values).norm().clamp_min(1.0))
                else:
                    diag.append(torch.tensor(1.0, device=device))
            diag = torch.stack(diag)
            w = 1.0 / diag
            w = w / w.sum() * w.shape[0]
        else:
            w = torch.ones(N, device=device)
        diff = (xyz_pred - ss) * mask3
        if loss_type == 'l1':
            per = diff.abs().reshape(N, -1).sum(dim=1) / per_denom
            agg['xyz_l1'].append(float((per * w).mean().item()))
        else:
            per = (diff ** 2).reshape(N, -1).sum(dim=1) / per_denom
            agg['xyz_mse'].append(float((per * w).mean().item()))

        agg['xyz_tv'].append(float(tv_loss_3d(xyz_pred).item()))
        agg['kl'].append(float((0.5 * (mean.pow(2) + logvar.exp() - logvar - 1)).mean().item()))

        if mask_logits is not None:
            N_, K_, M_ = mask_logits.shape
            device_ = mask_logits.device
            n_ix = torch.arange(N_, device=device_).view(N_, 1, 1).expand(N_, K_, M_)
            p_ix = prompt_part_id.view(N_, K_, 1).expand(N_, K_, M_)
            v0 = active_coords[:, 0].view(1, 1, M_).expand(N_, K_, M_)
            v1 = active_coords[:, 1].view(1, 1, M_).expand(N_, K_, M_)
            v2 = active_coords[:, 2].view(1, 1, M_).expand(N_, K_, M_)
            gt_b = membership_dense[n_ix, p_ix, v0, v1, v2]
            valid = (active_batch.view(1, 1, M_) == n_ix) & prompt_mask.view(N_, K_, 1)
            gt_f = gt_b.to(mask_logits.dtype)
            terms = seg_loss(mask_logits, gt_f, valid, prompt_mask, seg_loss_type=seg_type)
            for k in ('bce', 'dice', 'total'):
                if k in terms:
                    agg[f'seg_{k}'].append(float(terms[k].item()))

            pred_m = (mask_logits > 0) & valid
            gt_v = gt_b & valid
            inter = (pred_m & gt_v).sum(dim=-1).float()
            union = (pred_m | gt_v).sum(dim=-1).clamp(min=1).float()
            iou = inter / union
            for n in range(N_):
                for k in range(K_):
                    if prompt_mask[n, k]:
                        agg['mask_iou'].append(float(iou[n, k].item()))

        if (bi + 1) % 50 == 0:
            print(f'  batch {bi+1}/{len(loader)}  '
                  f'xyz_l1={np.mean(agg["xyz_l1"]):.4f}  '
                  f'mask_iou={np.mean(agg.get("mask_iou", [0])):.4f}',
                  flush=True)

    return {k: float(np.mean(v)) for k, v in agg.items() if len(v) > 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', required=True, type=str)
    parser.add_argument('--steps', required=True, nargs='+', type=int)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    cfg = json.load(open(output_dir / 'config.json'))
    tcfg = cfg['trainer']['args']
    device = 'cuda:0'

    results = {}
    for step in args.steps:
        print(f'\n=== step {step} (non-EMA) ===', flush=True)
        results[step] = eval_step(cfg, output_dir, step, device, tcfg)
        print(f'\nstep {step} summary:')
        for k, v in results[step].items():
            print(f'  {k:<16} {v:.4f}')

    print('\n========== comparison ==========')
    keys = sorted({k for d in results.values() for k in d})
    header = f'{"metric":<16} ' + ' '.join(f'step{s:<8}' for s in args.steps)
    print(header)
    for k in keys:
        vals = [results[s].get(k, float('nan')) for s in args.steps]
        row = f'{k:<16} ' + ' '.join(f'{v:<12.4f}' for v in vals)
        print(row)


if __name__ == '__main__':
    main()
