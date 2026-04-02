"""
Evaluate occ VAE reconstruction quality.
Test whether the occ decoder output is accurate enough to serve as
condition input for the xyz decoder (occ-conditioned decoding).
"""
import os
import sys
import numpy as np
import torch

# Use sam-3d-objects model classes (pixel_shuffle upsample)
os.environ['LIDRA_SKIP_INIT'] = '1'
sys.path.insert(0, '/root/jiahao/code/sam-3d-objects')
from sam3d_objects.model.backbone.tdfy_dit.models.sparse_structure_vae import (
    SparseStructureEncoder, SparseStructureDecoder
)

sys.path.insert(0, os.path.dirname(__file__))
from trellis.utils.data_utils import unnormlize, voxel2unit


def build_occ_models():
    """Build occ encoder and decoder with sam-3d-objects architecture."""
    encoder = SparseStructureEncoder(
        in_channels=1, latent_channels=8, num_res_blocks=2,
        num_res_blocks_middle=2, channels=[32, 128, 512],
    )
    decoder = SparseStructureDecoder(
        out_channels=1, latent_channels=8, num_res_blocks=2,
        num_res_blocks_middle=2, channels=[512, 128, 32],
        reshape_input_to_cube=False,
    )
    return encoder, decoder


def load_occ_volume(data_dir, instance, resolution=64):
    """Load all parts, return list of [1, 64, 64, 64] binary occupancy tensors."""
    npz_path = os.path.join(data_dir, instance, 'render_results.npz')
    dat = np.load(npz_path, allow_pickle=True)
    parts = []
    for i in range(len(dat['part_coords'])):
        coords_np = dat['part_coords'][i]
        coords = torch.tensor(coords_np).int().contiguous()
        occ = torch.zeros(1, resolution, resolution, resolution, dtype=torch.float32)
        occ[0, coords[:, 0], coords[:, 1], coords[:, 2]] = 1.0
        parts.append(occ)
    return parts


@torch.no_grad()
def evaluate_occ(encoder, decoder, data_dir, sample_ids, batch_size=16):
    encoder.eval().cuda()
    decoder.eval().cuda()

    all_iou = []
    all_precision = []
    all_recall = []
    all_f1 = []
    all_n_voxels = []
    all_extra = []    # false positives
    all_missing = []  # false negatives

    for idx, sid in enumerate(sample_ids):
        parts = load_occ_volume(data_dir, sid)
        if len(parts) == 0:
            continue

        gt_batch = torch.stack(parts)  # [P, 1, 64, 64, 64]

        for start in range(0, gt_batch.shape[0], batch_size):
            end = min(start + batch_size, gt_batch.shape[0])
            inp = gt_batch[start:end].cuda()
            z = encoder(inp, sample_posterior=False)
            logits = decoder(z)   # [B, 1, 64, 64, 64]
            pred = (logits > 0).float().cpu()
            gt = gt_batch[start:end]

            for b in range(pred.shape[0]):
                p = pred[b, 0]   # [64, 64, 64]
                g = gt[b, 0]     # [64, 64, 64]

                tp = (p * g).sum().item()
                fp = (p * (1 - g)).sum().item()
                fn = ((1 - p) * g).sum().item()

                iou = tp / (tp + fp + fn + 1e-8)
                precision = tp / (tp + fp + 1e-8)
                recall = tp / (tp + fn + 1e-8)
                f1 = 2 * precision * recall / (precision + recall + 1e-8)

                all_iou.append(iou)
                all_precision.append(precision)
                all_recall.append(recall)
                all_f1.append(f1)
                all_n_voxels.append(g.sum().item())
                all_extra.append(fp)
                all_missing.append(fn)

        if (idx + 1) % 20 == 0:
            print(f"  Processed {idx+1}/{len(sample_ids)} samples, {len(all_iou)} parts")

    return {
        'iou': np.array(all_iou),
        'precision': np.array(all_precision),
        'recall': np.array(all_recall),
        'f1': np.array(all_f1),
        'n_voxels': np.array(all_n_voxels),
        'extra': np.array(all_extra),
        'missing': np.array(all_missing),
    }


def main():
    data_dir = '/root/public-read/partgen_xl_data/part_renders'
    enc_ckpt = '/root/jiahao/code/sam-3d-objects/checkpoints/hf-download/checkpoints/ss_encoder_4w.pt'
    dec_ckpt = '/root/jiahao/code/sam-3d-objects/checkpoints/hf-download/checkpoints/ss_decoder.ckpt'

    # Same 100 samples as xyz VAE eval
    all_samples = sorted(os.listdir(data_dir))
    valid_samples = []
    for s in all_samples:
        if os.path.exists(os.path.join(data_dir, s, 'render_results.npz')):
            valid_samples.append(s)
        if len(valid_samples) >= 200:
            break
    sample_ids = valid_samples[:100]
    print(f"Testing on {len(sample_ids)} samples")

    # Load models
    print("Loading occ VAE...")
    encoder, decoder = build_occ_models()
    encoder.load_state_dict(torch.load(enc_ckpt, map_location='cpu', weights_only=True))
    decoder.load_state_dict(torch.load(dec_ckpt, map_location='cpu', weights_only=True))

    print("Evaluating...")
    metrics = evaluate_occ(encoder, decoder, data_dir, sample_ids)

    iou = metrics['iou']
    prec = metrics['precision']
    rec = metrics['recall']
    f1 = metrics['f1']
    nv = metrics['n_voxels']
    extra = metrics['extra']
    missing = metrics['missing']

    print(f"\n{'='*60}")
    print(f"  Occ VAE Reconstruction Quality")
    print(f"{'='*60}")
    print(f"  Total parts: {len(iou)}")
    print(f"")
    print(f"  IoU:       mean={iou.mean()*100:.2f}%  median={np.median(iou)*100:.2f}%  min={iou.min()*100:.2f}%  p5={np.percentile(iou,5)*100:.2f}%")
    print(f"  Precision: mean={prec.mean()*100:.2f}%  median={np.median(prec)*100:.2f}%  min={prec.min()*100:.2f}%")
    print(f"  Recall:    mean={rec.mean()*100:.2f}%  median={np.median(rec)*100:.2f}%  min={rec.min()*100:.2f}%")
    print(f"  F1:        mean={f1.mean()*100:.2f}%  median={np.median(f1)*100:.2f}%  min={f1.min()*100:.2f}%")
    print(f"  Extra voxels (FP):  mean={extra.mean():.1f}  max={extra.max():.0f}")
    print(f"  Missing voxels (FN): mean={missing.mean():.1f}  max={missing.max():.0f}")

    # Bucketed by part size (number of occupied voxels)
    print(f"\n  --- By part size (number of occupied voxels) ---")
    buckets = [
        ("tiny   (< 100 vox)", 0, 100),
        ("small  (100-500)",    100, 500),
        ("medium (500-2000)",   500, 2000),
        ("large  (≥ 2000)",     2000, 1e8),
    ]
    header = "  {:<30} {:>6}  {:>8}  {:>8}  {:>8}  {:>8}  {:>8}".format(
        "Bucket", "Count", "IoU", "Prec", "Recall", "FP", "FN")
    print(header)
    print("  " + "-" * 85)
    for bname, lo, hi in buckets:
        mask = (nv >= lo) & (nv < hi)
        n = mask.sum()
        if n == 0:
            print("  {:<30} {:>6}".format(bname, 0))
            continue
        row = "  {:<30} {:>6}  {:>7.2f}%  {:>7.2f}%  {:>7.2f}%  {:>8.1f}  {:>8.1f}".format(
            bname, n,
            iou[mask].mean() * 100,
            prec[mask].mean() * 100,
            rec[mask].mean() * 100,
            extra[mask].mean(),
            missing[mask].mean(),
        )
        print(row)


if __name__ == '__main__':
    main()
