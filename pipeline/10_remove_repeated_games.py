"""
STEP 10 — Remove repeated game records (added after the original pipeline).

The lower-band PGN files were written by two sampling runs (01a, 01b) that both
scanned the June-2026 archive from the start and appended to the same file, so
games 8,001-16,000 of band_1700_2200.pgn and band_2201_2700.pgn are the same
Lichess games (same [Site] URL) as games 1-8,000. This step identifies repeated
records by their Lichess URL, keeps the first occurrence, and writes a
de-duplicated copy of master_dataset_with_folds.parquet. Engine evaluations and
all features are reused unchanged; nothing is recomputed.

Input : CCE_RAW_DIR/band_*.pgn, CCE_FEATURES_DIR/master_dataset_with_folds.parquet
Output: CCE_DEDUP_DIR/master_dataset_with_folds.parquet  (default data/features_dedup)
        CCE_DEDUP_DIR/removed_game_ids.csv
"""
import os

import pandas as pd

RAW_DIR = os.environ.get("CCE_RAW_DIR", "data/raw_games")
FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")
DEDUP_DIR = os.environ.get("CCE_DEDUP_DIR", "data/features_dedup")
FILES = {  # same mapping as pipeline/02_engine_features.py
    "1700-2200": "band_1700_2200.pgn",
    "2201-2700": "band_2201_2700.pgn",
    "2700+": "band_2700_plus_DUMPSCAN.pgn",
}


def repeated_game_ids():
    """game_id = f"{band}__{k}" where k is the 1-based position in the PGN file
    (identical to iter_games() in 02_engine_features.py)."""
    rows = []
    for band, fname in FILES.items():
        first = {}
        k = 0
        with open(os.path.join(RAW_DIR, fname), encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("[Site "):
                    k += 1
                    url = line.split('"')[1]
                    if url in first:
                        rows.append((f"{band}__{k}", f"{band}__{first[url]}", url))
                    else:
                        first[url] = k
    return pd.DataFrame(rows, columns=["game_id", "same_record_as", "lichess_url"])


def main():
    rep = repeated_game_ids()
    master = pd.read_parquet(os.path.join(FEATURES_DIR, "master_dataset_with_folds.parquet"))
    n0, g0 = len(master), master["game_id"].nunique()
    out = master[~master["game_id"].isin(set(rep["game_id"]))].reset_index(drop=True)
    os.makedirs(DEDUP_DIR, exist_ok=True)
    out.to_parquet(os.path.join(DEDUP_DIR, "master_dataset_with_folds.parquet"), index=False)
    rep[["game_id", "same_record_as"]].to_csv(os.path.join(DEDUP_DIR, "removed_game_ids.csv"), index=False)
    print(f"repeated records: {len(rep)} games")
    print(f"rows {n0:,} -> {len(out):,}; games {g0:,} -> {out['game_id'].nunique():,}")
    for b, g in out.groupby("band"):
        print(f"  {b}: games={g['game_id'].nunique():,} plies={len(g):,} evaluated(ply>=20)={(g['ply'] >= 20).sum():,}")


if __name__ == "__main__":
    main()
