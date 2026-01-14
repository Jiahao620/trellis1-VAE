import pandas as pd
import os
metadata = pd.read_csv(os.path.join("/cuhk_sz/csz/sunwanhu/workspace/for_jiahao/TRELLIS/data", 'metadata.csv'))



def convert_metadata_csv(input_csv: str, output_csv: str):
    """
    Load a metadata CSV and convert columns:
      asset_id      -> sha256
      rendered      -> True
      source_folder -> local_path
    """

    df = pd.read_csv(input_csv)

    out_df = pd.DataFrame({
        "sha256": df["asset_id"],
        "rendered": True,
        "local_path": df["source_folder"],
    })

    out_df.to_csv(output_csv, index=False)


convert_metadata_csv(os.path.join("/cuhk_sz/csz/sunwanhu/workspace/for_jiahao/TRELLIS/data", 'metadata.csv'),
os.path.join("/cuhk_sz/csz/sunwanhu/workspace/for_jiahao/TRELLIS/data", 'metadata_new.csv'))