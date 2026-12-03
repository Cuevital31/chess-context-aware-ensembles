"""
run_all.py — experiment matrix for the journal revision (one queue per band).

  python run_all.py --band 2700+          # runs the whole queue for one band
  python run_all.py --band all            # all bands sequentially

Order = priority (most important for the paper first). Every run is
checkpointed (skipped if its JSON already exists), so the queue can be
interrupted and restarted safely.
"""
import argparse
import os
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count()))
warnings.filterwarnings("ignore")

from dbws_common import BANDS  # noqa: E402
from dbws_cv import run  # noqa: E402

N_INNER = 3  # 3 inner folds for the OOF meta-features (paper: 5); documented in README

QUEUE = [
    # (label,    features, split)
    ("y_cp300", "paper", "player_purged"),  # E1 main table + full baseline ladder
    ("y_wp",    "paper", "player_purged"),  # E2 label validity (win-probability blunder)
    ("y_cp300", "hist",  "player_purged"),  # E3 is A3's gain = in-game history?
    ("y_cp300", "blind", "player_purged"),  # E4 context-redundancy at 300cp, all bands
    ("y_wp",    "full",  "player_purged"),  # E5 strongest, most valid configuration
    ("y_wp",    "hist",  "player_purged"),  # E3 under the valid label
]
LEAKAGE_QUEUE = [  # E6 leakage ladder (one band is enough)
    ("y_cp300", "paper", "player"),
    ("y_cp300", "paper", "game"),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", default="all")
    a = ap.parse_args()
    bands = BANDS if a.band == "all" else [a.band]
    for b in bands:
        q = QUEUE + (LEAKAGE_QUEUE if b == "1700-2200" else [])
        for label, fs, split in q:
            try:
                run(b, label, fs, split, n_inner=N_INNER)
            except Exception as e:  # keep the queue alive
                print(f"!!! {b} {label} {fs} {split}: {e!r}", flush=True)
