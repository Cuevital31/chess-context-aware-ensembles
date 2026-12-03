"""
FINAL STEP — Merge master_dataset_v2 (cp/time/gap features) with the
chess structural features (material, mobility, king danger, passed/doubled
pawns) into the final master dataset for modeling.

Run in Colab (Drive already mounted).
"""

import os  # [repo] added for path configuration

import pandas as pd

FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
V2_PATH = f"{FEATURES_DIR}/master_dataset_v2.parquet"
OUT_PATH = f"{FEATURES_DIR}/master_dataset_final.parquet"

CHESS_FILES = {
    "1700-2200": f"{FEATURES_DIR}/1700-2200_chess_features.csv",
    "2201-2700": f"{FEATURES_DIR}/2201-2700_chess_features.csv",
    "2700+":     f"{FEATURES_DIR}/2700plus_chess_features.csv",
}

print("Loading master_dataset_v2...")
df = pd.read_parquet(V2_PATH)
print(f"  {len(df):,} rows")

print("Loading chess structural features...")
chess_dfs = []
for band, path in CHESS_FILES.items():
    c = pd.read_csv(path)
    # De-dupe defensively in case a resumed run produced a handful of
    # duplicate (game_id, ply) rows — keep first occurrence.
    c = c.drop_duplicates(subset=["band", "game_id", "ply"], keep="first")
    chess_dfs.append(c)
chess = pd.concat(chess_dfs, ignore_index=True)
print(f"  {len(chess):,} rows")

chess_cols = [c for c in chess.columns if c not in ("band", "game_id", "ply")]

print("Merging on (band, game_id, ply)...")
before_n = len(df)
df = df.merge(chess[["band", "game_id", "ply"] + chess_cols],
              on=["band", "game_id", "ply"], how="inner")
after_n = len(df)
print(f"  {before_n:,} -> {after_n:,} rows after inner merge "
      f"({before_n - after_n:,} dropped, {100*(before_n-after_n)/before_n:.4f}%)")

print("\n=== Final dataset overview ===")
print(f"Total rows: {len(df):,}")
print(f"Total games: {df['game_id'].nunique():,}")
print(f"Bands: {df['band'].value_counts().to_dict()}")
print(f"Total columns: {len(df.columns)}")
print(f"\nColumn list:\n{list(df.columns)}")

print(f"\nOverall blunder rate: {100*df['is_blunder'].mean():.2f}%")
print(f"Blunder rate by band:")
print(df.groupby("band")["is_blunder"].mean())

print(f"\nMissing values per column (top 10):")
print(df.isna().sum().sort_values(ascending=False).head(10))

df.to_parquet(OUT_PATH, index=False)
print(f"\nSaved final dataset to {OUT_PATH}")
print(f"File covers the full feature specification: time pressure (log_t, "
      f"low_time_flag_5s/10s/30s), uncertainty (log_gap, interaction term), "
      f"chess structural features (material/mobility/king_danger/passed/doubled "
      f"pawns), and control variables (move_number, elo, mover_color).")