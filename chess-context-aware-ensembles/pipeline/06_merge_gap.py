"""
STEP 3 — Merge cp/time-pressure dataset with multiPV gap data.
Adds the log-transformed features and interaction term matching the
published feature specification:

  Zaman:        log(t+1), t<5s, t<10s
  Belirsizlik:  log(1+g)  [g clipped to 0-1000 cp], log(t+1)*log(1+g)

Run in Colab (Drive already mounted).
"""

import os  # [repo] added for path configuration

import numpy as np
import pandas as pd

FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
TIME_PATH = f"{FEATURES_DIR}/master_dataset_with_time_features.parquet"
OUT_PATH = f"{FEATURES_DIR}/master_dataset_v2.parquet"

GAP_FILES = {
    "1700-2200": f"{FEATURES_DIR}/1700-2200_gap.csv",
    "2201-2700": f"{FEATURES_DIR}/2201-2700_gap.csv",
    "2700+":     f"{FEATURES_DIR}/2700plus_gap.csv",
}

print("Loading time-pressure dataset...")
df = pd.read_parquet(TIME_PATH)
print(f"  {len(df):,} rows")

print("Loading and combining gap files...")
gap_dfs = []
for band, path in GAP_FILES.items():
    g = pd.read_csv(path)
    gap_dfs.append(g)
gap = pd.concat(gap_dfs, ignore_index=True)
print(f"  {len(gap):,} rows")

print("Merging on (band, game_id, ply)...")
before_n = len(df)
df = df.merge(gap[["band", "game_id", "ply", "pv1_cp", "pv2_cp", "gap_cp"]],
              on=["band", "game_id", "ply"], how="inner")
after_n = len(df)
print(f"  {before_n:,} -> {after_n:,} rows after inner merge "
      f"({before_n - after_n:,} dropped, {100*(before_n-after_n)/before_n:.4f}%)")

# --- Time features ---
df["log_t"] = np.log1p(df["time_used_s"].clip(lower=0))
df["low_time_flag_5s"] = (df["clock_after_move_s"] < 5).astype(int)

# --- Uncertainty (gap) features ---
df["gap_clipped"] = df["gap_cp"].clip(lower=0, upper=1000)
df["log_gap"] = np.log1p(df["gap_clipped"])

# --- Interaction term ---
df["log_t_x_log_gap"] = df["log_t"] * df["log_gap"]

print("\n=== New feature summary ===")
print(df[["log_t", "low_time_flag_5s", "gap_clipped", "log_gap", "log_t_x_log_gap"]].describe())

print("\n=== Blunder rate by low_time_flag_5s ===")
print(df.groupby("low_time_flag_5s")["is_blunder"].mean())

print("\n=== Blunder rate by gap_clipped quartile ===")
df["_gap_q"] = pd.qcut(df["gap_clipped"], 4, duplicates="drop")
print(df.groupby("_gap_q", observed=True)["is_blunder"].mean())
df = df.drop(columns=["_gap_q"])

df.to_parquet(OUT_PATH, index=False)
print(f"\nSaved to {OUT_PATH}")