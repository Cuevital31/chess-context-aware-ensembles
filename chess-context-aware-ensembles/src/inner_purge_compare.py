"""
inner_purge_compare.py — Appendix C: compares the main runs (player_purged) with
the robustness runs in which the inner OOF / A3-hyper-parameter folds are also
purged of shared games (player_purged_inner).

  python src/dbws_cv.py --band <band> --split player_purged_inner --n-inner 3   (x3 bands)
  python src/inner_purge_compare.py
Writes results/analysis/inner_purge.json
"""
import json
import os

import pandas as pd

from dbws_analyze import bootstrap_aucs, ci
from dbws_common import ANALYSIS_DIR, RESULTS_DIR

M = ["HGB", "STACK", "STACK_CTX", "DBWS", "A3_STACK", "A3"]
C = [("DBWS", "STACK"), ("STACK_CTX", "STACK"), ("DBWS", "STACK_CTX"), ("A3", "DBWS")]
B = 300


def main():
    out = {}
    for b in ["1700-2200", "2201-2700", "2700plus"]:
        r = {}
        for sp in ["player_purged", "player_purged_inner"]:
            df = pd.read_parquet(os.path.join(RESULTS_DIR, f"{b}__y_cp300__paper__{sp}__oof.parquet"))
            pt, bo = bootstrap_aucs(df, M, B)
            r[sp] = {"auc": {m: round(pt[m], 4) for m in M},
                     "con": {f"{a}-{c}": [round(1000 * (pt[a] - pt[c]), 2)] + [round(1000 * x, 2) for x in ci(bo[a] - bo[c])]
                             for a, c in C}}
        j = json.load(open(os.path.join(RESULTS_DIR, f"{b}__y_cp300__paper__player_purged_inner.json")))
        r["folds_A3_gt_DBWS"] = sum(f["metrics"]["A3"]["auc"] > f["metrics"]["DBWS"]["auc"] for f in j["folds"])
        out[b] = r
        print(b, json.dumps(r), flush=True)
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    json.dump(out, open(os.path.join(ANALYSIS_DIR, "inner_purge.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
