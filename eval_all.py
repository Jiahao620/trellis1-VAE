"""
Unified evaluation: xyz VAE v0/v1 + occ VAE v0/v1
Uniformly sample 200 samples from partgen_xl_data/part_renders.
"""
import os
import sys
import json
import types
import numpy as np
import torch

# occ VAE uses sam-3d-objects model classes (pixel_shuffle upsample)
os.environ['LIDRA_SKIP_INIT'] = '1'
sys.path.insert(0, '/root/jiahao/code/sam-3d-objects')
import sam3d_objects.model.backbone.tdfy_dit.models.sparse_structure_vae as occ_vae_module

sys.path.insert(0, os.path.dirname(__file__))
from trellis.models.sparse_structure_vae import (
    SparseStructureEncoder as XyzEncoder,
    SparseStructureDecoder as XyzDecoder,
)
from trellis.utils.data_utils import unnormlize, voxel2unit


# ============================================================
#  Sampling
# ============================================================
def uniform_sample(data_dir, n=200, seed=42):
    """Uniformly sample n instances from data_dir."""
    all_samples = sorted(os.listdir(data_dir))
    valid = [s for s in all_samples
             if os.path.exists(os.path.join(data_dir, s, 'render_results.npz'))]
    rng = np.random.RandomState(seed)
    indices = rng.choice(len(valid), size=min(n, len(valid)), replace=False)
    indices.sort()
    return [valid[i] for i in indices]


# ============================================================
#  Data loading
# ============================================================
def load_parts(data_dir, instance, resolution=64):
    """Return (occ_list, xyz_list) for all parts of an instance."""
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
            unnormlize(voxel2unit(coords_np), center, scale), dtype=torch.float32)
        coords = torch.tensor(coords_np).int().contiguous()

        occ = torch.zeros(1, resolution, resolution, resolution, dtype=torch.float32)
        occ[0, coords[:, 0], coords[:, 1], coords[:, 2]] = 1.0

        xyz = torch.zeros(3, resolution, resolution, resolution, dtype=torch.float32)
        xyz[:, coords[:, 0], coords[:, 1], coords[:, 2]] = position.t()

        occ_parts.append(occ)
        xyz_parts.append(xyz)
    return occ_parts, xyz_parts


# ============================================================
#  XYZ VAE evaluation
# ============================================================
def build_xyz_models(config_path):
    with open(config_path) as f:
        cfg = json.load(f)
    enc = XyzEncoder(**cfg['models']['encoder']['args'])
    dec = XyzDecoder(**cfg['models']['decoder']['args'])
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
def eval_xyz(encoder, decoder, data_dir, sample_ids, batch_size=8):
    encoder.eval().cuda()
    decoder.eval().cuda()
    all_rel_l1, all_rel_l2, all_diag, all_abs_l1 = [], [], [], []

    for idx, sid in enumerate(sample_ids):
        _, xyz_parts = load_parts(data_dir, sid)
        if not xyz_parts:
            continue
        gt_batch = torch.stack(xyz_parts)
        recons = []
        for s in range(0, gt_batch.shape[0], batch_size):
            e = min(s + batch_size, gt_batch.shape[0])
            inp = gt_batch[s:e].cuda().float()
            z = encoder(inp, sample_posterior=False)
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
            l1_per_vox = diff.abs().sum(0)
            l2_per_vox = diff.norm(dim=0)
            mean_l1 = l1_per_vox.mean().item()
            mean_l2 = l2_per_vox.mean().item()
            all_rel_l1.append(mean_l1 / diag)
            all_rel_l2.append(mean_l2 / diag)
            all_diag.append(diag)
            all_abs_l1.append(diff.abs().mean().item())

        if (idx + 1) % 50 == 0:
            print(f"    {idx+1}/{len(sample_ids)} samples, {len(all_rel_l1)} parts")

    return {k: np.array(v) for k, v in
            [('rel_l1', all_rel_l1), ('rel_l2', all_rel_l2),
             ('diagonal', all_diag), ('abs_l1', all_abs_l1)]}


# ============================================================
#  OCC VAE evaluation
# ============================================================
def build_occ_models():
    enc = occ_vae_module.SparseStructureEncoder(
        in_channels=1, latent_channels=8, num_res_blocks=2,
        num_res_blocks_middle=2, channels=[32, 128, 512])
    dec = occ_vae_module.SparseStructureDecoder(
        out_channels=1, latent_channels=8, num_res_blocks=2,
        num_res_blocks_middle=2, channels=[512, 128, 32],
        reshape_input_to_cube=False)
    return enc, dec


@torch.no_grad()
def eval_occ(encoder, decoder, data_dir, sample_ids, batch_size=16):
    encoder.eval().cuda()
    decoder.eval().cuda()
    all_iou, all_prec, all_rec, all_nv, all_fp, all_fn = [], [], [], [], [], []

    for idx, sid in enumerate(sample_ids):
        occ_parts, _ = load_parts(data_dir, sid)
        if not occ_parts:
            continue
        gt_batch = torch.stack(occ_parts)
        for s in range(0, gt_batch.shape[0], batch_size):
            e = min(s + batch_size, gt_batch.shape[0])
            inp = gt_batch[s:e].cuda()
            z = encoder(inp, sample_posterior=False)
            logits = decoder(z)
            pred = (logits > 0).float().cpu()
            gt = gt_batch[s:e]
            for b in range(pred.shape[0]):
                p, g = pred[b, 0], gt[b, 0]
                tp = (p * g).sum().item()
                fp = (p * (1 - g)).sum().item()
                fn = ((1 - p) * g).sum().item()
                iou = tp / (tp + fp + fn + 1e-8)
                prec = tp / (tp + fp + 1e-8)
                rec = tp / (tp + fn + 1e-8)
                all_iou.append(iou)
                all_prec.append(prec)
                all_rec.append(rec)
                all_nv.append(g.sum().item())
                all_fp.append(fp)
                all_fn.append(fn)

        if (idx + 1) % 50 == 0:
            print(f"    {idx+1}/{len(sample_ids)} samples, {len(all_iou)} parts")

    return {k: np.array(v) for k, v in
            [('iou', all_iou), ('precision', all_prec), ('recall', all_rec),
             ('n_voxels', all_nv), ('extra', all_fp), ('missing', all_fn)]}


# ============================================================
#  Printing
# ============================================================
def print_xyz_stats(name, m):
    rl1, rl2, diag, al1 = m['rel_l1'], m['rel_l2'], m['diagonal'], m['abs_l1']
    print(f"\n{'='*70}")
    print(f"  {name}  ({len(rl1)} parts)")
    print(f"{'='*70}")
    print(f"  Diagonal (xyz space): mean={diag.mean():.4f}  min={diag.min():.4f}  max={diag.max():.4f}")
    print(f"  Abs L1 (per ch/vox):  mean={al1.mean():.6f}")
    print(f"  Rel L1 (sum3ch/diag): mean={rl1.mean()*100:.4f}%  median={np.median(rl1)*100:.4f}%  p95={np.percentile(rl1,95)*100:.4f}%  max={rl1.max()*100:.4f}%")
    print(f"  Rel L2 (norm/diag):   mean={rl2.mean()*100:.4f}%  median={np.median(rl2)*100:.4f}%  p95={np.percentile(rl2,95)*100:.4f}%  max={rl2.max()*100:.4f}%")
    # buckets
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


def print_occ_stats(name, m):
    iou, prec, rec, nv, fp, fn = m['iou'], m['precision'], m['recall'], m['n_voxels'], m['extra'], m['missing']
    print(f"\n{'='*70}")
    print(f"  {name}  ({len(iou)} parts)")
    print(f"{'='*70}")
    print(f"  IoU:       mean={iou.mean()*100:.2f}%  median={np.median(iou)*100:.2f}%  min={iou.min()*100:.2f}%  p5={np.percentile(iou,5)*100:.2f}%")
    print(f"  Precision: mean={prec.mean()*100:.2f}%  median={np.median(prec)*100:.2f}%  min={prec.min()*100:.2f}%")
    print(f"  Recall:    mean={rec.mean()*100:.2f}%  median={np.median(rec)*100:.2f}%  min={rec.min()*100:.2f}%")
    print(f"  FP: mean={fp.mean():.1f} max={fp.max():.0f}   FN: mean={fn.mean():.1f} max={fn.max():.0f}")
    buckets = [("tiny(<100vox)", 0, 100), ("small(100-500)", 100, 500),
               ("medium(500-2k)", 500, 2000), ("large(>=2k)", 2000, 1e8)]
    print(f"\n  {'Bucket':<22} {'N':>5}  {'IoU':>8}  {'Prec':>8}  {'Recall':>8}  {'FP':>6}  {'FN':>6}")
    print(f"  {'-'*68}")
    for bn, lo, hi in buckets:
        mask = (nv >= lo) & (nv < hi)
        n = mask.sum()
        if n == 0:
            print(f"  {bn:<22} {0:>5}")
            continue
        print(f"  {bn:<22} {n:>5}  {iou[mask].mean()*100:>7.2f}%  {prec[mask].mean()*100:>7.2f}%  {rec[mask].mean()*100:>7.2f}%  {fp[mask].mean():>6.1f}  {fn[mask].mean():>6.1f}")


# ============================================================
#  Main
# ============================================================
def main():
    data_dir = '/root/public-read/partgen_xl_data/part_renders'
    xyz_config = 'configs/vae/ss_vae_conv3d_16l8_fp16.json'

    sample_ids = uniform_sample(data_dir, n=200)
    print(f"Uniformly sampled {len(sample_ids)} samples from {len(os.listdir(data_dir))} total\n")

    # ---- XYZ VAE v0 ----
    print(">>> [1/4] xyz VAE v0 (step 60k, tanh*0.5)...")
    enc, dec = build_xyz_models(xyz_config)
    enc.load_state_dict(torch.load('outputs/ss_dense_only_xyz_vae_v1/ckpts/encoder_ema0.9999_step0060000.pt', map_location='cpu', weights_only=True))
    dec.load_state_dict(torch.load('outputs/ss_dense_only_xyz_vae_v1/ckpts/decoder_ema0.9999_step0060000.pt', map_location='cpu', weights_only=True))
    dec = patch_decoder_v0(dec)
    xyz_v0 = eval_xyz(enc, dec, data_dir, sample_ids)
    del enc, dec; torch.cuda.empty_cache()

    # ---- XYZ VAE v1 ----
    print(">>> [2/4] xyz VAE v1 (step 80k, clamp)...")
    enc, dec = build_xyz_models(xyz_config)
    enc.load_state_dict(torch.load('outputs/ss_dense_only_xyz_vae_v2/ckpts/encoder_ema0.9999_step0080000.pt', map_location='cpu', weights_only=True))
    dec.load_state_dict(torch.load('outputs/ss_dense_only_xyz_vae_v2/ckpts/decoder_ema0.9999_step0080000.pt', map_location='cpu', weights_only=True))
    xyz_v1 = eval_xyz(enc, dec, data_dir, sample_ids)
    del enc, dec; torch.cuda.empty_cache()

    # ---- OCC VAE v0 ----
    print(">>> [3/4] occ VAE v0 (ss_encoder.pt)...")
    enc, dec = build_occ_models()
    enc.load_state_dict(torch.load('/root/jiahao/code/sam-3d-objects/checkpoints/hf-download/checkpoints/ss_encoder.pt', map_location='cpu', weights_only=True))
    dec.load_state_dict(torch.load('/root/jiahao/code/sam-3d-objects/checkpoints/hf-download/checkpoints/ss_decoder.ckpt', map_location='cpu', weights_only=True))
    occ_v0 = eval_occ(enc, dec, data_dir, sample_ids)
    del enc, dec; torch.cuda.empty_cache()

    # ---- OCC VAE v1 ----
    print(">>> [4/4] occ VAE v1 (ss_encoder_4w.pt)...")
    enc, dec = build_occ_models()
    enc.load_state_dict(torch.load('/root/jiahao/code/sam-3d-objects/checkpoints/hf-download/checkpoints/ss_encoder_4w.pt', map_location='cpu', weights_only=True))
    dec.load_state_dict(torch.load('/root/jiahao/code/sam-3d-objects/checkpoints/hf-download/checkpoints/ss_decoder.ckpt', map_location='cpu', weights_only=True))
    occ_v1 = eval_occ(enc, dec, data_dir, sample_ids)
    del enc, dec; torch.cuda.empty_cache()

    # ---- Print all results ----
    print_xyz_stats("xyz VAE v0 (ss_dense_only_xyz_vae_v1, step 60k)", xyz_v0)
    print_xyz_stats("xyz VAE v1 (ss_dense_only_xyz_vae_v2, step 80k)", xyz_v1)
    print_occ_stats("occ VAE v0 (ss_encoder.pt + ss_decoder.ckpt)", occ_v0)
    print_occ_stats("occ VAE v1 (ss_encoder_4w.pt + ss_decoder.ckpt)", occ_v1)

    # ---- Comparison table ----
    print(f"\n{'='*70}")
    print(f"  Summary Comparison")
    print(f"{'='*70}")
    d_l1 = (xyz_v1['rel_l1'].mean() - xyz_v0['rel_l1'].mean()) / xyz_v0['rel_l1'].mean() * 100
    d_l2 = (xyz_v1['rel_l2'].mean() - xyz_v0['rel_l2'].mean()) / xyz_v0['rel_l2'].mean() * 100
    print(f"  xyz VAE: v1 vs v0  Rel L1 {d_l1:+.1f}%  Rel L2 {d_l2:+.1f}%")
    d_iou = (occ_v1['iou'].mean() - occ_v0['iou'].mean()) / occ_v0['iou'].mean() * 100
    print(f"  occ VAE: v1 vs v0  IoU {d_iou:+.2f}%  (v0={occ_v0['iou'].mean()*100:.2f}% → v1={occ_v1['iou'].mean()*100:.2f}%)")


if __name__ == '__main__':
    main()
