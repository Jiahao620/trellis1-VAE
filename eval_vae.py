"""
Evaluate xyz VAE reconstruction quality.
Compare v0 (ss_dense_only_xyz_vae_v1, step 60k) vs v1 (ss_dense_only_xyz_vae_v2, step 80k).
Metrics: relative L1 and L2 (absolute error / bbox diagonal).
"""
import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from trellis.models.sparse_structure_vae import SparseStructureEncoder, SparseStructureDecoder
from trellis.utils.data_utils import unnormlize, voxel2unit


def build_models(config_path):
    """Build encoder and decoder from config."""
    with open(config_path) as f:
        cfg = json.load(f)
    encoder = SparseStructureEncoder(**cfg['models']['encoder']['args'])
    decoder = SparseStructureDecoder(**cfg['models']['decoder']['args'])
    return encoder, decoder


def load_sample(data_dir, instance, resolution=64):
    """Load all parts of a sample, return list of [3, 64, 64, 64] tensors."""
    npz_path = os.path.join(data_dir, instance, 'render_results.npz')
    dat = np.load(npz_path, allow_pickle=True)
    num_part = len(dat['part_coords'])
    parts = []
    for i in range(num_part):
        coords_np = dat['part_coords'][i]
        center = dat['part_center'][i]
        scale = dat['part_scale'][i]
        position = torch.tensor(
            unnormlize(voxel2unit(coords_np), center, scale),
            dtype=torch.float32,
        )
        coords = torch.tensor(coords_np).int().contiguous()
        ss = torch.zeros(3, resolution, resolution, resolution, dtype=torch.float32)
        ss[:, coords[:, 0], coords[:, 1], coords[:, 2]] = position.t()
        parts.append(ss)
    return parts


def compute_metrics(gt, pred, mask):
    """
    Compute relative L1 and L2 per part.
    gt, pred: [3, D, H, W]
    mask: [D, H, W] boolean
    Returns (rel_l1, rel_l2) or None if no valid voxels.
    """
    if not mask.any():
        return None

    gt_vals = gt[:, mask]       # [3, N]
    pred_vals = pred[:, mask]   # [3, N]

    # Compute diagonal in xyz value space (world coordinates)
    xyz_min = gt_vals.min(dim=1).values  # [3]
    xyz_max = gt_vals.max(dim=1).values  # [3]
    diagonal = (xyz_max - xyz_min).norm().clamp_min(0.01).item()
    diff = (pred_vals - gt_vals)  # [3, N]

    # Per-voxel L1 and L2
    l1_per_voxel = diff.abs().sum(dim=0)       # [N]
    l2_per_voxel = diff.norm(dim=0)            # [N]

    mean_l1 = l1_per_voxel.mean().item()
    mean_l2 = l2_per_voxel.mean().item()

    rel_l1 = mean_l1 / diagonal
    rel_l2 = mean_l2 / diagonal
    return rel_l1, rel_l2, diagonal


@torch.no_grad()
def evaluate(encoder, decoder, data_dir, sample_ids, batch_size=8, v0_mode=False):
    """
    Run encode → decode on all parts of given samples, compute metrics.
    v0_mode: if True, apply tanh*0.5 post-processing to decoder output.
    """
    encoder.eval().cuda()
    decoder.eval().cuda()

    all_rel_l1 = []
    all_rel_l2 = []
    all_diag = []

    for idx, sid in enumerate(sample_ids):
        parts = load_sample(data_dir, sid)
        if len(parts) == 0:
            continue

        # Batch all parts
        gt_batch = torch.stack(parts)  # [P, 3, 64, 64, 64]
        num_parts = gt_batch.shape[0]

        # Process in mini-batches to avoid OOM
        all_recon = []
        for start in range(0, num_parts, batch_size):
            end = min(start + batch_size, num_parts)
            inp = gt_batch[start:end].cuda().float()
            z = encoder(inp, sample_posterior=False)
            recon = decoder(z)

            if v0_mode:
                # v0 was trained with tanh*0.5 in OutputHead
                # Current code has clamp(-1,1), so we need to undo clamp and apply tanh*0.5
                # But since we load v0 weights, the decoder's xyz_head output before clamp
                # is what tanh*0.5 was applied to during training.
                # We need to override the OutputHead forward for v0.
                # Actually, the clamp in current code means: if decoder outputs something
                # in [-1,1] range, it stays. For v0 weights, the network learned to output
                # values that after tanh*0.5 would be in [-0.5, 0.5].
                # Since we already ran through the current code (with clamp), we need
                # to re-run with tanh*0.5 instead.
                pass  # Handled by patching below

            all_recon.append(recon.cpu())

        recon_batch = torch.cat(all_recon, dim=0)  # [P, 3, 64, 64, 64]

        # Compute per-part metrics
        for p in range(num_parts):
            gt_p = gt_batch[p]       # [3, 64, 64, 64]
            recon_p = recon_batch[p]  # [3, 64, 64, 64]
            mask_p = gt_p.abs().sum(dim=0) > 1e-6  # occupied voxels

            result = compute_metrics(gt_p, recon_p, mask_p)
            if result is not None:
                rel_l1, rel_l2, diag = result
                all_rel_l1.append(rel_l1)
                all_rel_l2.append(rel_l2)
                all_diag.append(diag)

        if (idx + 1) % 20 == 0:
            print(f"  Processed {idx+1}/{len(sample_ids)} samples, {len(all_rel_l1)} parts so far")

    return {
        'rel_l1': np.array(all_rel_l1),
        'rel_l2': np.array(all_rel_l2),
        'diagonal': np.array(all_diag),
    }


def patch_decoder_v0(decoder):
    """
    Patch the decoder's OutputHead to use tanh*0.5 instead of clamp(-1,1),
    matching v0's training behavior.
    """
    out_layer = decoder.out_layer

    original_forward = out_layer.__class__.forward

    def v0_forward(self, x):
        x = self.shared(x)
        xyz = torch.tanh(self.xyz_head(x)) * 0.5
        return xyz

    import types
    out_layer.forward = types.MethodType(v0_forward, out_layer)
    return decoder


def print_stats(name, metrics):
    rel_l1 = metrics['rel_l1']
    rel_l2 = metrics['rel_l2']
    diag = metrics['diagonal']
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  Total parts evaluated: {len(rel_l1)}")
    print(f"  Diagonal stats: mean={diag.mean():.4f}, min={diag.min():.4f}, max={diag.max():.4f}")
    print(f"")
    print(f"  --- ALL parts ---")
    print(f"  Relative L1 (|error| / diagonal):")
    print(f"    mean:   {rel_l1.mean()*100:.4f}%")
    print(f"    std:    {rel_l1.std()*100:.4f}%")
    print(f"    median: {np.median(rel_l1)*100:.4f}%")
    print(f"    max:    {rel_l1.max()*100:.4f}%")
    print(f"    min:    {rel_l1.min()*100:.4f}%")
    print(f"    p95:    {np.percentile(rel_l1, 95)*100:.4f}%")
    print(f"    p99:    {np.percentile(rel_l1, 99)*100:.4f}%")
    print(f"")
    print(f"  Relative L2 (||error||₂ / diagonal):")
    print(f"    mean:   {rel_l2.mean()*100:.4f}%")
    print(f"    std:    {rel_l2.std()*100:.4f}%")
    print(f"    median: {np.median(rel_l2)*100:.4f}%")
    print(f"    max:    {rel_l2.max()*100:.4f}%")
    print(f"    min:    {rel_l2.min()*100:.4f}%")
    print(f"    p95:    {np.percentile(rel_l2, 95)*100:.4f}%")
    print(f"    p99:    {np.percentile(rel_l2, 99)*100:.4f}%")


def main():
    data_dir = '/root/public-read/partgen_xl_data/part_renders'
    config_path = 'configs/vae/ss_vae_conv3d_16l8_fp16.json'

    v0_enc_ckpt = 'outputs/ss_dense_only_xyz_vae_v1/ckpts/encoder_ema0.9999_step0060000.pt'
    v0_dec_ckpt = 'outputs/ss_dense_only_xyz_vae_v1/ckpts/decoder_ema0.9999_step0060000.pt'
    v1_enc_ckpt = 'outputs/ss_dense_only_xyz_vae_v2/ckpts/encoder_ema0.9999_step0080000.pt'
    v1_dec_ckpt = 'outputs/ss_dense_only_xyz_vae_v2/ckpts/decoder_ema0.9999_step0080000.pt'

    # Select 100 samples deterministically
    all_samples = sorted(os.listdir(data_dir))
    # Filter to ones that have render_results.npz
    valid_samples = []
    for s in all_samples:
        if os.path.exists(os.path.join(data_dir, s, 'render_results.npz')):
            valid_samples.append(s)
        if len(valid_samples) >= 200:  # scan enough to get 100 good ones
            break
    # Use first 100
    sample_ids = valid_samples[:100]
    print(f"Testing on {len(sample_ids)} samples")

    # ---- Evaluate v0 ----
    print("\n>>> Loading v0 model (step 60k, tanh*0.5 output)...")
    enc_v0, dec_v0 = build_models(config_path)
    enc_v0.load_state_dict(torch.load(v0_enc_ckpt, map_location='cpu', weights_only=True))
    dec_v0.load_state_dict(torch.load(v0_dec_ckpt, map_location='cpu', weights_only=True))
    dec_v0 = patch_decoder_v0(dec_v0)  # Apply tanh*0.5 to match v0 training
    print(">>> Evaluating v0...")
    metrics_v0 = evaluate(enc_v0, dec_v0, data_dir, sample_ids)
    del enc_v0, dec_v0
    torch.cuda.empty_cache()

    # ---- Evaluate v1 ----
    print("\n>>> Loading v1 model (step 80k, clamp(-1,1) output)...")
    enc_v1, dec_v1 = build_models(config_path)
    enc_v1.load_state_dict(torch.load(v1_enc_ckpt, map_location='cpu', weights_only=True))
    dec_v1.load_state_dict(torch.load(v1_dec_ckpt, map_location='cpu', weights_only=True))
    # v1 uses current code as-is (clamp(-1,1))
    print(">>> Evaluating v1...")
    metrics_v1 = evaluate(enc_v1, dec_v1, data_dir, sample_ids)
    del enc_v1, dec_v1
    torch.cuda.empty_cache()

    # ---- Print results ----
    print_stats("v0 (ss_dense_only_xyz_vae_v1, step 60k)", metrics_v0)
    print_stats("v1 (ss_dense_only_xyz_vae_v2, step 80k)", metrics_v1)

    # ---- Bucketed comparison by diagonal size ----
    print(f"\n{'='*60}")
    print(f"  Comparison by part size (v0 vs v1)")
    print(f"{'='*60}")
    buckets = [
        ("tiny   (diag < 0.05)", 0.0, 0.05),
        ("small  (0.05 ≤ diag < 0.15)", 0.05, 0.15),
        ("medium (0.15 ≤ diag < 0.50)", 0.15, 0.50),
        ("large  (diag ≥ 0.50)", 0.50, 100.0),
    ]
    diag = metrics_v0['diagonal']  # same for both
    print(f"\n  {'Bucket':<35} {'Count':>6}  {'v0 relL1':>10}  {'v1 relL1':>10}  {'Δ':>8}  {'v0 relL2':>10}  {'v1 relL2':>10}  {'Δ':>8}")
    print(f"  {'-'*110}")
    for bname, lo, hi in buckets:
        mask = (diag >= lo) & (diag < hi)
        n = mask.sum()
        if n == 0:
            print(f"  {bname:<35} {n:>6}")
            continue
        v0_l1 = metrics_v0['rel_l1'][mask].mean() * 100
        v1_l1 = metrics_v1['rel_l1'][mask].mean() * 100
        v0_l2 = metrics_v0['rel_l2'][mask].mean() * 100
        v1_l2 = metrics_v1['rel_l2'][mask].mean() * 100
        d_l1 = (v1_l1 - v0_l1) / v0_l1 * 100
        d_l2 = (v1_l2 - v0_l2) / v0_l2 * 100
        print(f"  {bname:<35} {n:>6}  {v0_l1:>9.4f}%  {v1_l1:>9.4f}%  {d_l1:>+7.1f}%  {v0_l2:>9.4f}%  {v1_l2:>9.4f}%  {d_l2:>+7.1f}%")

    # ---- Overall comparison ----
    print(f"\n  {'Overall':<35} {len(diag):>6}", end="")
    delta_l1 = (metrics_v1['rel_l1'].mean() - metrics_v0['rel_l1'].mean()) / metrics_v0['rel_l1'].mean() * 100
    delta_l2 = (metrics_v1['rel_l2'].mean() - metrics_v0['rel_l2'].mean()) / metrics_v0['rel_l2'].mean() * 100
    print(f"  {metrics_v0['rel_l1'].mean()*100:>9.4f}%  {metrics_v1['rel_l1'].mean()*100:>9.4f}%  {delta_l1:>+7.1f}%  {metrics_v0['rel_l2'].mean()*100:>9.4f}%  {metrics_v1['rel_l2'].mean()*100:>9.4f}%  {delta_l2:>+7.1f}%")


if __name__ == '__main__':
    main()
