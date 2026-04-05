"""
Evaluate xyz VAE v3 (occ-conditioned) vs v0/v1.
Uniformly sample 200 samples, same seed as eval_all.py.
"""
import os
import sys
import json
import types
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from trellis.models.sparse_structure_vae import (
    SparseStructureEncoder, SparseStructureDecoder,
)
from trellis.utils.data_utils import unnormlize, voxel2unit


def uniform_sample(data_dir, n=200, seed=42):
    all_samples = sorted(os.listdir(data_dir))
    valid = [s for s in all_samples
             if os.path.exists(os.path.join(data_dir, s, 'render_results.npz'))]
    rng = np.random.RandomState(seed)
    indices = rng.choice(len(valid), size=min(n, len(valid)), replace=False)
    indices.sort()
    return [valid[i] for i in indices]


def load_parts(data_dir, instance, resolution=64):
    npz_path = os.path.join(data_dir, instance, 'render_results.npz')
    dat = np.load(npz_path, allow_pickle=True)
    occ_parts, xyz_parts = [], []
    for i in range(len(dat['part_coords'])):
        try:
            coords_np = np.array(dat['part_coords'][i], dtype=np.int64)
            center = np.array(dat['part_center'][i], dtype=np.float64)
            scale = np.array(dat['part_scale'][i], dtype=np.float64)
        except (ValueError, TypeError):
            continue
        if coords_np.ndim != 2 or coords_np.shape[1] != 3 or len(coords_np) == 0:
            continue
        position = torch.tensor(
            unnormlize(coords_np / (resolution - 1) - 0.5, center, scale), dtype=torch.float32)
        coords = torch.tensor(coords_np).int().contiguous()

        occ = torch.zeros(1, resolution, resolution, resolution, dtype=torch.float32)
        occ[0, coords[:, 0], coords[:, 1], coords[:, 2]] = 1.0

        xyz = torch.zeros(3, resolution, resolution, resolution, dtype=torch.float32)
        xyz[:, coords[:, 0], coords[:, 1], coords[:, 2]] = position.t()

        occ_parts.append(occ)
        xyz_parts.append(xyz)
    return occ_parts, xyz_parts


def build_xyz_models(config_path):
    with open(config_path) as f:
        cfg = json.load(f)
    enc = SparseStructureEncoder(**cfg['models']['encoder']['args'])
    dec = SparseStructureDecoder(**cfg['models']['decoder']['args'])
    return enc, dec


def patch_decoder_v0(decoder):
    out_layer = decoder.out_layer
    def v0_forward(self, x):
        x = self.shared(x)
        xyz = torch.tanh(self.xyz_head(x)) * 0.5
        return xyz
    out_layer.forward = types.MethodType(v0_forward, out_layer)
    return decoder


@torch.no_grad()
def eval_xyz(encoder, decoder, data_dir, sample_ids, batch_size=8,
             occ_encoder=None):
    encoder.eval().cuda()
    decoder.eval().cuda()
    if occ_encoder is not None:
        occ_encoder.eval().cuda()
    all_rel_l1, all_rel_l2, all_diag, all_abs_l1 = [], [], [], []

    for idx, sid in enumerate(sample_ids):
        occ_parts, xyz_parts = load_parts(data_dir, sid)
        if not xyz_parts:
            continue
        gt_batch = torch.stack(xyz_parts)
        occ_batch = torch.stack(occ_parts) if occ_encoder is not None else None
        recons = []
        for s in range(0, gt_batch.shape[0], batch_size):
            e = min(s + batch_size, gt_batch.shape[0])
            inp = gt_batch[s:e].cuda().float()
            z = encoder(inp, sample_posterior=False)
            if occ_encoder is not None:
                occ_z = occ_encoder(occ_batch[s:e].cuda().float(), sample_posterior=False)
                recons.append(decoder(z, occ_latent=occ_z).cpu())
            else:
                recons.append(decoder(z).cpu())
        recon_batch = torch.cat(recons, 0)

        for p in range(gt_batch.shape[0]):
            gt_p = gt_batch[p]
            rec_p = recon_batch[p]
            mask = gt_p.abs().sum(0) > 1e-6
            if not mask.any():
                continue
            gt_v = gt_p[:, mask]
            pr_v = rec_p[:, mask]
            xyz_min = gt_v.min(1).values
            xyz_max = gt_v.max(1).values
            diag = (xyz_max - xyz_min).norm().clamp_min(0.01).item()
            diff = (pr_v - gt_v)
            mean_l1 = diff.abs().sum(0).mean().item()
            mean_l2 = diff.norm(dim=0).mean().item()
            all_rel_l1.append(mean_l1 / diag)
            all_rel_l2.append(mean_l2 / diag)
            all_diag.append(diag)
            all_abs_l1.append(diff.abs().mean().item())

        if (idx + 1) % 50 == 0:
            print(f"    {idx+1}/{len(sample_ids)} samples, {len(all_rel_l1)} parts")

    return {k: np.array(v) for k, v in
            [('rel_l1', all_rel_l1), ('rel_l2', all_rel_l2),
             ('diagonal', all_diag), ('abs_l1', all_abs_l1)]}


def print_xyz_stats(name, m):
    rl1, rl2, diag, al1 = m['rel_l1'], m['rel_l2'], m['diagonal'], m['abs_l1']
    print(f"\n{'='*70}")
    print(f"  {name}  ({len(rl1)} parts)")
    print(f"{'='*70}")
    print(f"  Diagonal (xyz space): mean={diag.mean():.4f}  min={diag.min():.4f}  max={diag.max():.4f}")
    print(f"  Abs L1 (per ch/vox):  mean={al1.mean():.6f}")
    print(f"  Rel L1 (sum3ch/diag): mean={rl1.mean()*100:.4f}%  median={np.median(rl1)*100:.4f}%  p95={np.percentile(rl1,95)*100:.4f}%  max={rl1.max()*100:.4f}%")
    print(f"  Rel L2 (norm/diag):   mean={rl2.mean()*100:.4f}%  median={np.median(rl2)*100:.4f}%  p95={np.percentile(rl2,95)*100:.4f}%  max={rl2.max()*100:.4f}%")
    buckets = [("tiny(d<0.05)", 0, 0.05), ("small(0.05-0.15)", 0.05, 0.15),
               ("medium(0.15-0.50)", 0.15, 0.50), ("large(d>=0.50)", 0.50, 1e6)]
    print(f"\n  {'Bucket':<22} {'N':>5}  {'AbsL1':>10}  {'RelL1':>10}  {'RelL2':>10}")
    print(f"  {'-'*62}")
    for bn, lo, hi in buckets:
        mask = (diag >= lo) & (diag < hi)
        n = mask.sum()
        if n == 0:
            print(f"  {bn:<22} {0:>5}")
            continue
        print(f"  {bn:<22} {n:>5}  {al1[mask].mean():>10.6f}  {rl1[mask].mean()*100:>9.4f}%  {rl2[mask].mean()*100:>9.4f}%")


def main():
    data_dir = '/root/public-read/partgen_xl_data/part_renders'
    occ_enc_ckpt = '/root/jiahao/code/sam-3d-objects/checkpoints/hf-download/checkpoints/ss_encoder.pt'

    sample_ids = uniform_sample(data_dir, n=200)
    print(f"Uniformly sampled {len(sample_ids)} samples\n")

    results = {}

    # ---- v0 (step 60k, tanh*0.5) ----
    print(">>> [1/3] xyz VAE v0 (step 60k)...")
    enc, dec = build_xyz_models('configs/vae/ss_vae_conv3d_16l8_fp16.json')
    enc.load_state_dict(torch.load('outputs/ss_dense_only_xyz_vae_v1/ckpts/encoder_ema0.9999_step0060000.pt', map_location='cpu', weights_only=True))
    dec.load_state_dict(torch.load('outputs/ss_dense_only_xyz_vae_v1/ckpts/decoder_ema0.9999_step0060000.pt', map_location='cpu', weights_only=True))
    dec = patch_decoder_v0(dec)
    results['v0'] = eval_xyz(enc, dec, data_dir, sample_ids)
    del enc, dec; torch.cuda.empty_cache()

    # ---- v1 (step 80k, clamp) ----
    print(">>> [2/3] xyz VAE v1 (step 80k)...")
    enc, dec = build_xyz_models('configs/vae/ss_vae_conv3d_16l8_fp16.json')
    enc.load_state_dict(torch.load('outputs/ss_dense_only_xyz_vae_v2/ckpts/encoder_ema0.9999_step0080000.pt', map_location='cpu', weights_only=True))
    dec.load_state_dict(torch.load('outputs/ss_dense_only_xyz_vae_v2/ckpts/decoder_ema0.9999_step0080000.pt', map_location='cpu', weights_only=True))
    results['v1'] = eval_xyz(enc, dec, data_dir, sample_ids)
    del enc, dec; torch.cuda.empty_cache()

    # ---- v3 (step 10k, occ-conditioned) ----
    print(">>> [3/3] xyz VAE v3 occ-cond (step 10k)...")
    enc, dec = build_xyz_models('configs/vae/ss_vae_conv3d_16l8_fp16_occ_cond.json')
    enc.load_state_dict(torch.load('outputs/ss_dense_only_xyz_vae_v3_occ_cond/ckpts/encoder_ema0.9999_step0080000.pt', map_location='cpu', weights_only=True))
    dec.load_state_dict(torch.load('outputs/ss_dense_only_xyz_vae_v3_occ_cond/ckpts/decoder_ema0.9999_step0080000.pt', map_location='cpu', weights_only=True))
    # Load frozen occ encoder
    occ_enc = SparseStructureEncoder(
        in_channels=1, latent_channels=8, num_res_blocks=2,
        num_res_blocks_middle=2, channels=[32, 128, 512])
    occ_enc.load_state_dict(torch.load(occ_enc_ckpt, map_location='cpu', weights_only=True))
    results['v3'] = eval_xyz(enc, dec, data_dir, sample_ids, occ_encoder=occ_enc)
    del enc, dec, occ_enc; torch.cuda.empty_cache()

    # ---- Print ----
    print_xyz_stats("v0 (step 60k, tanh*0.5)", results['v0'])
    print_xyz_stats("v1 (step 80k, clamp, size_reweight)", results['v1'])
    print_xyz_stats("v3 occ-cond (step 10k)", results['v3'])

    # ---- Comparison table ----
    print(f"\n{'='*70}")
    print(f"  Comparison")
    print(f"{'='*70}")
    buckets = [("tiny(d<0.05)", 0, 0.05), ("small(0.05-0.15)", 0.05, 0.15),
               ("medium(0.15-0.50)", 0.15, 0.50), ("large(d>=0.50)", 0.50, 1e6),
               ("ALL", 0, 1e6)]
    diag = results['v0']['diagonal']
    print(f"\n  {'Bucket':<22} {'N':>5}  {'v0 RelL1':>10}  {'v1 RelL1':>10}  {'v3 RelL1':>10}  {'v3 vs v1':>10}")
    print(f"  {'-'*72}")
    for bn, lo, hi in buckets:
        mask = (diag >= lo) & (diag < hi)
        n = mask.sum()
        if n == 0:
            continue
        v0_l1 = results['v0']['rel_l1'][mask].mean() * 100
        v1_l1 = results['v1']['rel_l1'][mask].mean() * 100
        v3_l1 = results['v3']['rel_l1'][mask].mean() * 100
        delta = (v3_l1 - v1_l1) / v1_l1 * 100
        print(f"  {bn:<22} {n:>5}  {v0_l1:>9.4f}%  {v1_l1:>9.4f}%  {v3_l1:>9.4f}%  {delta:>+9.1f}%")

    print(f"\n  {'Bucket':<22} {'N':>5}  {'v0 AbsL1':>10}  {'v1 AbsL1':>10}  {'v3 AbsL1':>10}  {'v3 vs v1':>10}")
    print(f"  {'-'*72}")
    for bn, lo, hi in buckets:
        mask = (diag >= lo) & (diag < hi)
        n = mask.sum()
        if n == 0:
            continue
        v0_a = results['v0']['abs_l1'][mask].mean()
        v1_a = results['v1']['abs_l1'][mask].mean()
        v3_a = results['v3']['abs_l1'][mask].mean()
        delta = (v3_a - v1_a) / v1_a * 100
        print(f"  {bn:<22} {n:>5}  {v0_a:>10.6f}  {v1_a:>10.6f}  {v3_a:>10.6f}  {delta:>+9.1f}%")


if __name__ == '__main__':
    main()
