import os
import pandas as pd
from tqdm import tqdm

root_dir = "/cuhk_sz_image_tmp"
folders = ["renders", "renders_2", "renders_3"]

header = ["sha256", "rendered", "local_path"]
data = []

for folder in folders:
    sub_folder = os.path.join(root_dir, folder)

    if not os.path.exists(sub_folder):
        continue

    for item in tqdm(os.listdir(sub_folder)):
        asset_dir = os.path.join(sub_folder, item)
        if not os.path.isdir(asset_dir):
            continue

        # 只判断 mesh.ply 是否存在
        if os.path.exists(os.path.join(asset_dir, "mesh.ply")):
            data.append([item, True, folder])

# 写 CSV
df = pd.DataFrame(data, columns=header)
csv_path = os.path.join('data', "metadata.csv")
df.to_csv(csv_path, index=False)

print(f"Saved {len(df)} entries to {csv_path}")