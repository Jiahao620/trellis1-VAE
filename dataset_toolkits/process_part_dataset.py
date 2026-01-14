import os
import csv
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


def process_one_folder(subdir: Path, output_root: Path):
    records = []

    # npz_files = list(subdir.glob("*.npz"))
    # if len(npz_files) == 0:
    #     print(f"[WARN] no npz in {subdir}")
    #     return records

    npz_path = subdir / "render_results_2.npz"
    dat = np.load(npz_path,allow_pickle=True)

    part_coords = dat["part_coords"]
    part_center = dat["part_center"]
    part_scale = dat["part_scale"]

    P = len(part_coords)
    base = subdir.name

    output_root.mkdir(parents=True, exist_ok=True)

    for i in range(P):
        coords_i = part_coords[i]
        num_voxels = coords_i.shape[0] if coords_i.ndim >= 1 else 1

        fname = f"{base}_{i}.npz"
        out_path = output_root / fname

        np.savez_compressed(
            out_path,
            part_coords=coords_i,
            part_center=part_center[i],
            part_scale=part_scale[i],
        )

        records.append([fname, "true", str(num_voxels)])

    return records


def process_npz_folders_with_csv(
    input_root,
    output_root,
    csv_path,
    num_workers=8
):
    input_root = Path(input_root)
    output_root = Path(output_root)
    csv_path = Path(csv_path)

    subdirs = [p for p in input_root.iterdir() if p.is_dir()]
    print(f"Found {len(subdirs)} folders")

    all_records = []

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(process_one_folder, sd, output_root)
            for sd in subdirs
        ]

        for f in as_completed(futures):
            try:
                recs = f.result()
                all_records.extend(recs)
            except Exception as e:
                print("[ERROR]", e)

    # 写 CSV（一次性）
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sha256", "voxelized", "num_voxels"])
        writer.writerows(all_records)

    print(f"Done. CSV saved to {csv_path}")
    print(f"Total parts: {len(all_records)}")


process_npz_folders_with_csv(
    input_root="/cuhk_sz/csz/sunwanhu/dataset/data_sample",
    output_root="/cuhk_sz/csz/sunwanhu/dataset/parts_tmp",
    csv_path="/cuhk_sz/csz/sunwanhu/dataset/parts_tmp/part_sample_voxels.csv",
    num_workers=16
)