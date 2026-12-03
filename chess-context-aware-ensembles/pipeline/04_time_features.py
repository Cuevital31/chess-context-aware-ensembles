"""
STEP 2 — Time-pressure feature engineering.

Derives, per move:
  - clock_before_move_s   : the mover's clock reading BEFORE this move
                             (base_time_s for their first move, else their
                             own previous clock_after_move_s)
  - time_used_s           : clock_before_move_s + increment_s - clock_after_move_s
                             (how many seconds the mover actually spent thinking)
  - remaining_fraction    : clock_after_move_s / base_time_s
                             (0 = flag on empty, 1 = full time still on clock)
  - low_time_flag_10s     : clock_after_move_s < 10
  - low_time_flag_30s     : clock_after_move_s < 30
  - elo_diff              : mover_elo - opponent_elo
  - move_number           : full-move number (ply // 2 + 1)

Run in Colab (Drive already mounted).
"""

import os  # [repo] added for path configuration

import pandas as pd

FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
IN_PATH = f"{FEATURES_DIR}/master_dataset.parquet"
OUT_PATH = f"{FEATURES_DIR}/master_dataset_with_time_features.parquet"

df = pd.read_parquet(IN_PATH)
print(f"Loaded {len(df):,} rows")

# Sort so that, within each (game, color), plies are in chronological order —
# required for the lag/shift to correctly pick up "this player's own previous move"
df = df.sort_values(["game_id", "mover_color", "ply"]).reset_index(drop=True)

# clock_before_move_s: previous clock reading for the SAME player in the SAME game.
# First move by that color in the game has no previous reading -> falls back to base_time_s.
df["clock_before_move_s"] = (
    df.groupby(["game_id", "mover_color"])["clock_after_move_s"].shift(1)
)
df["clock_before_move_s"] = df["clock_before_move_s"].fillna(df["base_time_s"])

df["time_used_s"] = (
    df["clock_before_move_s"] + df["increment_s"].fillna(0) - df["clock_after_move_s"]
)
# Guard against negative artifacts (e.g. lag/pairing edge cases) — clip at 0
df["time_used_s"] = df["time_used_s"].clip(lower=0)

df["remaining_fraction"] = df["clock_after_move_s"] / df["base_time_s"]
df["remaining_fraction"] = df["remaining_fraction"].clip(upper=1.0)  # safety

df["low_time_flag_10s"] = (df["clock_after_move_s"] < 10).astype(int)
df["low_time_flag_30s"] = (df["clock_after_move_s"] < 30).astype(int)

df["elo_diff"] = df["mover_elo"] - df["opponent_elo"]
df["move_number"] = (df["ply"] // 2) + 1

# Restore original row order (game_id, ply overall — not split by color) for readability
df = df.sort_values(["game_id", "ply"]).reset_index(drop=True)

print("\n=== Sanity checks ===")
print(df[["clock_before_move_s", "time_used_s", "remaining_fraction",
          "low_time_flag_10s", "low_time_flag_30s", "elo_diff"]].describe())

print("\n=== Blunder rate by low_time_flag_10s ===")
print(df.groupby("low_time_flag_10s")["is_blunder"].mean())

print("\n=== Blunder rate by low_time_flag_30s ===")
print(df.groupby("low_time_flag_30s")["is_blunder"].mean())

df.to_parquet(OUT_PATH, index=False)
print(f"\nSaved to {OUT_PATH}")