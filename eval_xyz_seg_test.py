"""Evaluate XYZ+Seg VAE checkpoints on the held-out Hypersim test split.

Mirrors the trainer's `run_validation` logic but runs on `split='test'`
(last 150 Hypersim cases) instead of val. Metrics: xyz_l1, xyz_tv, kl,
seg_bce, seg_dice, mask_iou, occ_iou (pred mag > 0 vs gt occ).

Usage:
    CUDA_VISIBLE_DEVICES=0 python eval_xyz_seg_test.py \
        --output_dir outputs/ss_dense_xyz_seg_v2_split_cosine_vaeidx \
        --ckpt_steps 10000 20000 30000 40000 \
        --use_ema --num_samples 512 --batch_size 4
"""

from __future__ import annotations
import argparse
import collections
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from trellis import datasets, models
from trellis.models.sparse_structure_vae import SparseStructureEncoder


@torch.no_grad()
def sample_active_and_prompts(occ, count_per_vox, membership_dense,
                              num_prompts, max_active_per_sample):
    """Reimplementation of the trainer's helper; run per-sample."""
    N = occ.shape[0]
    K = num_prompts
    device = occ.device

    active_coords_list, active_batch_list = [], []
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

    if not active_coords_list:
        empty = torch.zeros(0, 3, dtype=torch.long, device=device)
        return empty, torch.zeros(0, dtype=torch.long, device=device), \
               prompt_coords, prompt_part_id, prompt_mask
    return (torch.cat(active_coords_list, dim=0),
            torch.cat(active_batch_list, dim=0),
            prompt_coords, prompt_part_id, prompt_mask)


def tv_loss_3d(x):
    dx = (x[:, :, 1:, :, :] - x[:, :, :-1, :, :]).abs()
    dy = (x[:, :, :, 1:, :] - x[:, :, :, :-1, :]).abs()
    dz = (x[:, :, :, :, 1:] - x[:, :, :, :, :-1]).abs()
    return dx.mean() + dy.mean() + dz.mean()


def build_occ_encoder(ckpt_path: str, device: torch.device):
    enc = SparseStructureEncoder(
        in_channels=1, latent_channels=8, num_res_blocks=2,
        num_res_blocks_middle=2, channels=[32, 128, 512],
    ).to(device).eval()
    state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    enc.load_state_dict(state)
    for p in enc.parameters():
        p.requires_grad = False
    return enc


def build_models(cfg: dict, encoder_ckpt: Path, decoder_ckpt: Path,
                 device: torch.device):
    enc_cls = getattr(models, cfg['models']['encoder']['name'])
    dec_cls = getattr(models, cfg['models']['decoder']['name'])
    enc = enc_cls(**cfg['models']['encoder']['args']).to(device)
    dec = dec_cls(**cfg['models']['decoder']['args']).to(device)
    enc.load_state_dict(torch.load(encoder_ckpt, map_location='cpu', weights_only=True))
    dec.load_state_dict(torch.load(decoder_ckpt, map_location='cpu', weights_only=True))
    enc.eval()
    dec.eval()
    return enc, dec


def build_test_dataset(cfg: dict, split: str = 'test'):
    ds_args = dict(cfg['dataset']['args'])
    ds_args['split'] = split
    ds_args['partgen_ratio'] = 0.0
    ds_args.pop('partgen_root', None)
    return datasets.HypersimXYZ(roots='unused', **ds_args)


@torch.no_grad()
def evaluate_ckpt(cfg, enc, dec, occ_enc, test_ds, device, num_samples,
                  batch_size, num_prompts, max_active, K_max,
                  seg_loss_type='bce+dice', loss_type='l1'):
    loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=4,
        collate_fn=test_ds.collate_fn,
    )
    agg = collections.defaultdict(list)
    seen = 0
    t0 = time.time()
    for data in loader:
        if seen >= num_samples:
            break
        ss = data['ss'].to(device)
        occ = data['occ'].to(device)
        pmc = data['part_membership_coords'].to(device)
        pmp = data['part_membership_part'].to(device)
        pmb = data['part_membership_batch'].to(device)
        N, R = ss.shape[0], ss.shape[-1]

        z, mean, logvar = enc(
            ss.float(), occ.float(),
            part_membership=(pmb, pmc, pmp),
            sample_posterior=False, return_raw=True,
        )

        membership_dense = torch.zeros(
            N, K_max, R, R, R, dtype=torch.bool, device=device,
        )
        membership_dense[pmb, pmp.clamp(0, K_max - 1),
                         pmc[:, 0], pmc[:, 1], pmc[:, 2]] = True
        count_per_vox = membership_dense.sum(dim=1)

        (active_coords, active_batch, prompt_coords,
         prompt_part_id, prompt_mask) = sample_active_and_prompts(
            occ, count_per_vox, membership_dense, num_prompts, max_active,
        )

        occ_latent = occ_enc(occ.float(), sample_posterior=False) if occ_enc is not None else None
        if active_coords.numel() > 0:
            xyz_pred, mask_logits = dec(
                z, occ_latent=occ_latent,
                prompt_coords=prompt_coords,
                active_coords=active_coords,
                active_batch=active_batch,
            )
        else:
            xyz_pred = dec(z, occ_latent=occ_latent)
            mask_logits = None

        # XYZ reconstruction on occupied voxels (no size reweight — test).
        gt_xyz = ss.float()
        mask3 = occ.float().expand_as(xyz_pred)
        denom = mask3.reshape(mask3.shape[0], -1).sum(1).clamp_min(1.0)
        diff = (xyz_pred - gt_xyz) * mask3
        if loss_type == 'l1':
            agg['xyz_l1'].append(
                float((diff.abs().reshape(diff.shape[0], -1).sum(1) / denom).mean().item())
            )
        else:
            agg['xyz_mse'].append(
                float(((diff ** 2).reshape(diff.shape[0], -1).sum(1) / denom).mean().item())
            )
        agg['xyz_tv'].append(float(tv_loss_3d(xyz_pred).item()))
        agg['kl'].append(float(
            0.5 * torch.mean(mean.pow(2) + logvar.exp() - logvar - 1).item()
        ))

        # Occupancy-shaped prediction magnitude (not a real metric but cheap).
        pred_mag = xyz_pred.abs().sum(dim=1, keepdim=True) > 1e-4
        gt_occ = occ > 0.5
        inter = (pred_mag & gt_occ).float().sum(dim=(1, 2, 3, 4))
        union = (pred_mag | gt_occ).float().sum(dim=(1, 2, 3, 4)).clamp_min(1.0)
        for i in range(N):
            agg['pred_mag_iou'].append(float((inter[i] / union[i]).item()))

        if mask_logits is not None:
            N_, K_, M_ = mask_logits.shape
            n_ix = torch.arange(N_, device=device).view(N_, 1, 1).expand(N_, K_, M_)
            p_ix = prompt_part_id.view(N_, K_, 1).expand(N_, K_, M_)
            v0 = active_coords[:, 0].view(1, 1, M_).expand(N_, K_, M_)
            v1 = active_coords[:, 1].view(1, 1, M_).expand(N_, K_, M_)
            v2 = active_coords[:, 2].view(1, 1, M_).expand(N_, K_, M_)
            gt = membership_dense[n_ix, p_ix, v0, v1, v2]
            valid = (active_batch.view(1, 1, M_) == n_ix) & prompt_mask.view(N_, K_, 1)

            # BCE + Dice (match trainer formulation).
            if 'bce' in seg_loss_type:
                logits_full = mask_logits.masked_fill(~valid, 0.0)
                bce = F.binary_cross_entropy_with_logits(
                    logits_full, gt.to(mask_logits.dtype), reduction='none'
                )
                bce = (bce * valid.float()).sum() / valid.float().sum().clamp_min(1.0)
                agg['seg_bce'].append(float(bce.item()))
            if 'dice' in seg_loss_type:
                probs = torch.sigmoid(mask_logits) * valid.float()
                gt_v = gt.to(mask_logits.dtype) * valid.float()
                num = 2 * (probs * gt_v).sum(dim=-1) + 1.0
                den = probs.sum(dim=-1) + gt_v.sum(dim=-1) + 1.0
                dice = 1.0 - num / den
                weights = prompt_mask.float()
                dice_mean = (dice * weights).sum() / weights.sum().clamp_min(1.0)
                agg['seg_dice'].append(float(dice_mean.item()))

            # mask IoU over valid prompts.
            pred_m = (mask_logits > 0) & valid
            gt_m = gt & valid
            inter_m = (pred_m & gt_m).sum(dim=-1).float()
            union_m = (pred_m | gt_m).sum(dim=-1).clamp(min=1).float()
            iou = inter_m / union_m
            for n_i in range(N_):
                for k_i in range(K_):
                    if prompt_mask[n_i, k_i]:
                        agg['mask_iou'].append(float(iou[n_i, k_i].item()))

        seen += N

    elapsed = time.time() - t0
    metrics = {k: float(np.mean(v)) for k, v in agg.items() if len(v) > 0}
    metrics['_n_samples'] = int(seen)
    metrics['_elapsed_s'] = round(elapsed, 2)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Path with config.json + ckpts/')
    parser.add_argument('--ckpt_steps', type=int, nargs='+', default=None,
                        help='Steps to evaluate. Default: all available.')
    parser.add_argument('--use_ema', action='store_true', default=True)
    parser.add_argument('--no_ema', dest='use_ema', action='store_false')
    parser.add_argument('--ema_rate', type=str, default='0.9999')
    parser.add_argument('--num_samples', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_prompts', type=int, default=8)
    parser.add_argument('--max_active', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out_name', type=str, default='test_metrics.json')
    parser.add_argument('--split', type=str, default='test',
                        choices=('val', 'test'),
                        help='Which held-out split to evaluate on.')
    parser.add_argument('--index_path', type=str, default=None,
                        help='Override dataset.args.index_path (use e.g. the '
                             'v2 index so different runs evaluate on '
                             'the same cases).')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    ckpt_dir = output_dir / 'ckpts'
    with open(output_dir / 'config.json') as f:
        cfg = json.load(f)

    ema_tag = f'_ema{args.ema_rate}' if args.use_ema else ''

    # Discover ckpt steps if not specified.
    if args.ckpt_steps is None:
        steps = set()
        for p in ckpt_dir.glob(f'encoder{ema_tag}_step*.pt'):
            s = int(p.stem.split('step')[-1])
            steps.add(s)
        args.ckpt_steps = sorted(steps)
    if not args.ckpt_steps:
        raise RuntimeError(f'no ckpts found under {ckpt_dir} with suffix {ema_tag!r}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    print(f'[eval] config: {output_dir / "config.json"}')
    print(f'[eval] ckpt_steps: {args.ckpt_steps}')
    print(f'[eval] use_ema: {args.use_ema}, ema_tag: {ema_tag!r}')
    print(f'[eval] num_samples: {args.num_samples}')

    if args.index_path is not None:
        cfg['dataset']['args']['index_path'] = args.index_path
        print(f'[eval] index_path override → {args.index_path}')
    test_ds = build_test_dataset(cfg, split=args.split)
    print(f'[eval] split={args.split}, {len(test_ds)} instances, '
          f'{len({s["case"] for s in test_ds.hypersim_samples})} unique cases')

    occ_ckpt = cfg['trainer']['args'].get('occ_encoder_ckpt')
    occ_enc = build_occ_encoder(occ_ckpt, device) if occ_ckpt and os.path.exists(occ_ckpt) else None
    if occ_enc is not None:
        print(f'[eval] occ encoder loaded from {occ_ckpt}')

    K_max = cfg['dataset']['args'].get('num_parts_max', 32)
    results = {}
    for step in args.ckpt_steps:
        enc_path = ckpt_dir / f'encoder{ema_tag}_step{step:07d}.pt'
        dec_path = ckpt_dir / f'decoder{ema_tag}_step{step:07d}.pt'
        if not (enc_path.exists() and dec_path.exists()):
            print(f'[eval] skip step={step}: ckpt missing')
            continue
        enc, dec = build_models(cfg, enc_path, dec_path, device)
        # Reset RNG so prompt sampling is deterministic across ckpts.
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        metrics = evaluate_ckpt(
            cfg, enc, dec, occ_enc, test_ds, device,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            num_prompts=args.num_prompts,
            max_active=args.max_active,
            K_max=K_max,
            seg_loss_type=cfg['trainer']['args'].get('seg_loss_type', 'bce+dice'),
            loss_type=cfg['trainer']['args'].get('loss_type', 'l1'),
        )
        results[step] = metrics
        print(f'[step {step}] ' + ', '.join(
            f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
            for k, v in metrics.items()
        ))
        del enc, dec
        torch.cuda.empty_cache()

    out = {
        'ckpt_dir': str(ckpt_dir),
        'split': args.split,
        'use_ema': args.use_ema,
        'ema_rate': args.ema_rate if args.use_ema else None,
        'num_samples': args.num_samples,
        'eval_set_size': len(test_ds),
        'metrics': results,
    }
    out_path = output_dir / args.out_name
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'[eval] saved → {out_path}')


if __name__ == '__main__':
    main()
