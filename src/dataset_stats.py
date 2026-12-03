"""
dataset_stats.py — descriptive statistics for the data section of the paper
(Table "Evaluation data per rating band" and the time-control share).

Games are counted in the master dataset (all plies); plies, movers and blunder
rates refer to the evaluation data (ply >= 20, i.e. the per-band caches).

  python src/dataset_stats.py
Writes results/analysis/dataset_stats.json and results/analysis/tables/dataset.tex
"""
import json
import os

import pandas as pd

from dbws_common import ANALYSIS_DIR, BANDS, MASTER, cache_path, load_band


def main():
    master = pd.read_parquet(MASTER, columns=["band", "game_id", "ply"])
    out, rows = {}, []
    tc_all = []
    for b in BANDS:
        d = load_band(b)
        m = master[master["band"] == b]
        r = {
            "games": int(m["game_id"].nunique()),
            "plies_all": int(len(m)),
            "plies_evaluated": int(len(d)),
            "movers": int(d["mover_username"].nunique()),
            "cp300_rate": float(d["y_cp300"].mean()),
            "wp_rate": float(d["y_wp"].mean()),
        }
        out[b] = r
        tc_all.append(d["time_control"])
        rows.append(f"{b.replace('-', '--')} & {r['games']:,} & {r['plies_evaluated']:,} & {r['movers']:,} & "
                    f"{100 * r['cp300_rate']:.2f}\\% & {100 * r['wp_rate']:.2f}\\% \\\\".replace(",", "{,}"))
    tc = pd.concat(tc_all).value_counts(normalize=True)
    out["time_control_share_top3"] = {k: float(v) for k, v in tc.head(3).items()}
    out["time_control_share_top3_total"] = float(tc.head(3).sum())
    out["total"] = {k: int(sum(out[b][k] for b in BANDS)) for k in ["games", "plies_all", "plies_evaluated"]}
    os.makedirs(os.path.join(ANALYSIS_DIR, "tables"), exist_ok=True)
    json.dump(out, open(os.path.join(ANALYSIS_DIR, "dataset_stats.json"), "w"), indent=1)
    tex = ("Band & Games & Plies & Movers & cp300 rate & WP rate \\\\\n\\midrule\n" + "\n".join(rows) + "\n")
    open(os.path.join(ANALYSIS_DIR, "tables", "dataset.tex"), "w", encoding="utf8").write(tex)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
