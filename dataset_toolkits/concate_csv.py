import pandas as pd

csv1 = "/cuhk_sz/csz/sunwanhu/workspace/for_jiahao/TRELLIS/data/info/voxelized_0.csv"
csv2 = "/cuhk_sz/csz/sunwanhu/workspace/for_jiahao/TRELLIS/data/info/voxelized_1.csv"
csv3 = "/cuhk_sz/csz/sunwanhu/workspace/for_jiahao/TRELLIS/data/info/voxelized_0_fixed.csv"

out_csv = "/cuhk_sz/csz/sunwanhu/workspace/for_jiahao/TRELLIS/data/voxelized.csv"

dfs = [
    pd.read_csv(csv1),
    pd.read_csv(csv2),
    pd.read_csv(csv3),
]

merged = pd.concat(dfs, ignore_index=True)
merged.to_csv(out_csv, index=False)

print(f"Saved to {out_csv}, rows = {len(merged)}")