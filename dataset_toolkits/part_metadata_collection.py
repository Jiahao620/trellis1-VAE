import argparse
import csv
import os
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed


def _process_one(item_path: str, item: str):
    """Load one npz and return (item, num_voxels) or None."""
    npz_path = os.path.join(item_path, "render_results.npz")
    if not os.path.exists(npz_path):
        return None
    try:
        data = np.load(npz_path, allow_pickle=True)
        num_voxel = data['coords'].shape[0]
        return (item, 'True', num_voxel)
    except Exception:
        return None


def collect_stats(input_dir: str, num_workers: int = 16):
    """Collect per-instance voxel stats from render_results.npz files."""
    instances = sorted(os.listdir(input_dir))
    header = ['sha256', 'voxelized', 'num_voxels']
    rows = []

    futures = {}
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for item in instances:
            item_path = os.path.join(input_dir, item)
            fut = executor.submit(_process_one, item_path, item)
            futures[fut] = item

        for fut in tqdm(as_completed(futures), total=len(futures)):
            result = fut.result()
            if result is not None:
                rows.append(list(result))

    rows.sort(key=lambda r: r[0])
    return header, rows


def main():
    parser = argparse.ArgumentParser(description="Summarize voxel counts per instance")
    parser.add_argument("--input_dir", help="Directory containing instance subfolders with render_results.npz")
    parser.add_argument("--save_dir", help="Directory to write the CSV summary into")
    parser.add_argument("--output_name", default="part_sample_voxels.csv", help="Output CSV filename (default: part_sample_voxels.csv)")
    parser.add_argument("--num_workers", type=int, default=16, help="Number of parallel workers")
    args = parser.parse_args()

    header, rows = collect_stats(args.input_dir, args.num_workers)

    os.makedirs(args.save_dir, exist_ok=True)
    output_path = os.path.join(args.save_dir, args.output_name)

    with open(output_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()



