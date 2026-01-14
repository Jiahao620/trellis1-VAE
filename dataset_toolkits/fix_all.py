import pandas as pd
import subprocess
from pathlib import Path

# -----------------------------
# 配置区（你只需要改这里）
# -----------------------------
CSV_PATH = "/cuhk_sz/csz/sunwanhu/workspace/for_jiahao/TRELLIS/data/missing_from_subsets.csv"
DATA_ROOT = Path("/cuhk_sz_image_tmp")
BLENDER_BIN = "/cuhk_sz/csz/sunwanhu/tools/blender-3.0.1-linux-x64/blender"  # 或 /usr/bin/blender
SANITIZE_SCRIPT = "fix_plyfile.py"

# 输出目录（修复后的 ply）
OUT_ROOT = Path("fixed_ply")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# -----------------------------
# 读取 CSV
# -----------------------------
df = pd.read_csv(CSV_PATH)

print(f"[INFO] Loaded {len(df)} rows from CSV")

# -----------------------------
# 遍历并修复
# -----------------------------
failed = []

for idx, row in df.iterrows():
    sha256 = str(row["sha256"])
    local_path = str(row["local_path"])

    in_ply = DATA_ROOT / local_path / sha256 / "mesh.ply"
    out_ply = DATA_ROOT / local_path / sha256 / "mesh_fixed.ply"

    if not in_ply.exists():
        print(f"[MISS] {in_ply}")
        failed.append((sha256, "missing input"))
        continue

    cmd = [
        BLENDER_BIN,
        "-b",
        "-P", SANITIZE_SCRIPT,
        "--",
        str(in_ply),
        str(out_ply),
    ]

    try:
        subprocess.check_call(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"[OK] {sha256}")
    except subprocess.CalledProcessError as e:
        print(f"[FAIL] {sha256}")
        failed.append((sha256, "blender failed"))

# -----------------------------
# 失败记录导出
# -----------------------------
if failed:
    fail_df = pd.DataFrame(failed, columns=["sha256", "reason"])
    fail_df.to_csv("failed_fix.csv", index=False)
    print(f"[WARN] {len(failed)} failed, written to failed_fix.csv")
else:
    print("[DONE] All meshes fixed successfully!")