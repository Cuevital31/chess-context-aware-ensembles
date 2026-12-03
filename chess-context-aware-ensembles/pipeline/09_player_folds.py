"""
STEP 5 — Player-based GroupKFold split preparation.

Prevents data leakage: the same player's games must never appear in both
train and test folds (a model could otherwise partly "memorize" a player's
style/ambiance instead of learning genuine blunder patterns — the exact
issue flagged in the literature review's "Third Gap").

Group key: mover_username (the player who is about to move — this is the
person whose blunder we're predicting, so this is the correct grouping
unit, not game_id or white/black player of the game as a whole).

Produces, per band:
  - a fold assignment column (fold_0 .. fold_4) added to the dataset
  - diagnostic stats: distinct players per fold, games per fold,
    blunder rate per fold (should be roughly stable across folds if the
    split is reasonable)

Run in Colab (Drive already mounted).
"""

import os  # [repo] added for path configuration

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
IN_PATH = f"{FEATURES_DIR}/master_dataset_final.parquet"
OUT_PATH = f"{FEATURES_DIR}/master_dataset_with_folds.parquet"

N_FOLDS = 5

print("Loading final dataset...")
df = pd.read_parquet(IN_PATH)
print(f"  {len(df):,} rows, {df['game_id'].nunique():,} games")

df["fold"] = -1

print("\n=== Per-band GroupKFold assignment ===")
for band in df["band"].unique():
    mask = df["band"] == band
    sub = df.loc[mask]
    n_players = sub["mover_username"].nunique()
    print(f"\n{band}: {len(sub):,} rows, {n_players:,} distinct movers")

    if n_players < N_FOLDS:
        print(f"  WARNING: fewer distinct players ({n_players}) than folds "
              f"({N_FOLDS}) — this band cannot be safely GroupKFold-split "
              f"this way. Flagging for manual review.")
        continue

    gkf = GroupKFold(n_splits=N_FOLDS)
    # GroupKFold needs an array; use mover_username as the group
    groups = sub["mover_username"].values
    fold_assignment = np.full(len(sub), -1)
    for fold_idx, (_, test_idx) in enumerate(gkf.split(sub, groups=groups)):
        fold_assignment[test_idx] = fold_idx
    df.loc[mask, "fold"] = fold_assignment

    # Diagnostics for this band
    band_df = df.loc[mask]
    print(f"  {'Fold':<6}{'Rows':>10}{'Players':>10}{'Blunder %':>12}")
    for f in range(N_FOLDS):
        fold_rows = band_df[band_df["fold"] == f]
        print(f"  {f:<6}{len(fold_rows):>10,}{fold_rows['mover_username'].nunique():>10,}"
              f"{100*fold_rows['is_blunder'].mean():>11.2f}%")

    # Leakage check: no player should appear in more than one fold
    player_fold_counts = band_df.groupby("mover_username")["fold"].nunique()
    leaking_players = (player_fold_counts > 1).sum()
    print(f"  Leakage check: {leaking_players} players appear in >1 fold "
          f"(should be 0)")

print("\n=== Overall fold distribution ===")
print(df["fold"].value_counts().sort_index())

unassigned = (df["fold"] == -1).sum()
if unassigned > 0:
    print(f"\nWARNING: {unassigned:,} rows unassigned to any fold "
          f"(likely from a band flagged above)")

df.to_parquet(OUT_PATH, index=False)
print(f"\nSaved to {OUT_PATH}")
print("\nUsage in modeling: filter df['band']==X, then use df['fold'] as the "
      "held-out test fold (0..4), training on the other 4 — this guarantees "
      "no player's games leak between train and test within a band.")