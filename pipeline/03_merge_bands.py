"""
STEP 1 — Combine the three per-band feature CSVs into one master dataset.

Run in Colab (Drive already mounted).
"""

import os  # [repo] added for path configuration

import pandas as pd

FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
FILES = {
    "1700-2200": f"{FEATURES_DIR}/1700-2200_features.csv",
    "2201-2700": f"{FEATURES_DIR}/2201-2700_features.csv",
    "2700+":     f"{FEATURES_DIR}/2700plus_features.csv",
}
OUTPUT_PATH = f"{FEATURES_DIR}/master_dataset.parquet"

dfs = []
for band, path in FILES.items():
    df = pd.read_csv(path)
    df["band"] = band  # ensure consistent, overwrite in case of any inconsistency
    dfs.append(df)
    print(f"{band:12s} loaded: {len(df):,} rows, {df['game_id'].nunique():,} games")

master = pd.concat(dfs, ignore_index=True)

# Basic dtype cleanup
int_cols = ["white_elo", "black_elo", "ply", "mover_elo", "opponent_elo",
            "cp_before", "cp_after", "cp_loss", "is_blunder",
            "increment_s", "base_time_s"]
for col in int_cols:
    master[col] = pd.to_numeric(master[col], errors="coerce")

master["clock_after_move_s"] = pd.to_numeric(master["clock_after_move_s"], errors="coerce")

print(f"\nMaster dataset: {len(master):,} rows across {master['game_id'].nunique():,} games")
print(f"Bands: {master['band'].value_counts().to_dict()}")
print(f"Missing clock_after_move_s: {master['clock_after_move_s'].isna().sum():,} "
      f"({100*master['clock_after_move_s'].isna().mean():.2f}%)")

master.to_parquet(OUTPUT_PATH, index=False)
print(f"\nSaved to {OUTPUT_PATH}")