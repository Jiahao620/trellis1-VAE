import pandas as pd

# ---------- 1. 读取 CSV ----------
metadata = pd.read_csv("/cuhk_sz/csz/sunwanhu/workspace/for_jiahao/TRELLIS/data/metadata.csv")
subset1 = pd.read_csv("/cuhk_sz_image_tmp/voxelized_0.csv")
subset2 = pd.read_csv("/cuhk_sz_image_tmp/voxelized_1.csv")

# ---------- 2. 收集子集中出现过的 sha256 ----------
subset_sha256 = set(subset1["sha256"]) | set(subset2["sha256"])

# ---------- 3. 过滤：metadata 中未出现在两个子集里的 ----------
missing = metadata[~metadata["sha256"].isin(subset_sha256)]

# ---------- 4. 只保留需要的列 ----------
result = missing[["sha256", "rendered","local_path"]]

# ---------- 5. 导出 ----------
result.to_csv("/cuhk_sz/csz/sunwanhu/workspace/for_jiahao/TRELLIS/data/missing_from_subsets.csv", index=False)

print(f"Done! {len(result)} rows written to missing_from_subsets.csv")