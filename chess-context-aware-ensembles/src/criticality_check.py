"""
criticality_check.py — robustness of the main conclusions to the definitional link
between the MultiPV gap g and the cp300 label.

If g >= 300 cp, every move other than the engine's best loses at least 300 cp, so
any non-best move is a cp300 blunder by construction. We therefore re-evaluate
all methods on the subset g < 300 cp (no move is a blunder by definition) and
report AUCs and the key paired contrasts with player-cluster bootstrap CIs.

  python criticality_check.py --B 300
Writes analysis/criticality.json and analysis/tables/criticality.tex
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from dbws_analyze import bootstrap_aucs, ci

from dbws_common import RESULTS_DIR as RES, ANALYSIS_DIR as OUT  # [repo] paths from config
BANDS = [("1700-2200", "1700--2200"), ("2201-2700", "2201--2700"), ("2700plus", "2700+")]
METHODS = ["HGB", "VOTE", "STACK", "STACK_CTX", "DBWS", "A3_STACK", "A3"]
CONTRASTS = [("DBWS", "STACK"), ("STACK_CTX", "STACK"), ("DBWS", "STACK_CTX"), ("A3", "DBWS"), ("A3", "A3_STACK")]
G_MAX = 300.0


def main(B):
    out = {}
    for band, _ in BANDS:
        for label in ["y_cp300", "y_wp"]:
            name = f"{band}__{label}__paper__player_purged"
            f = os.path.join(RES, name + "__oof.parquet")
            if not os.path.exists(f):
                continue
            df = pd.read_parquet(f)
            crit = df["g"].values >= G_MAX
            r = {
                "n_all": int(len(df)), "n_noncrit": int((~crit).sum()),
                "share_critical": float(crit.mean()),
                "pos_rate_critical": float(df["y"].values[crit].mean()),
                "pos_rate_noncrit": float(df["y"].values[~crit].mean()),
                "share_of_positives_in_critical": float(df["y"].values[crit].sum() / df["y"].sum()),
            }
            point, boots = bootstrap_aucs(df, METHODS, B, mask=~crit)
            r["auc"] = {m: float(point[m]) for m in METHODS}
            r["auc_ci"] = {m: ci(boots[m]) for m in METHODS}
            r["contrasts"] = {}
            for a, b in CONTRASTS:
                d = boots[a] - boots[b]
                r["contrasts"][f"{a}-{b}"] = {
                    "delta": float(point[a] - point[b]), "ci": ci(d), "p_le0": float((d <= 0).mean())}
            out[name] = r
            print(name, json.dumps({k: v for k, v in r.items() if k not in ("auc_ci",)}, indent=None)[:600], flush=True)
    with open(os.path.join(OUT, "criticality.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    # LaTeX table: cp300 label, g < 300 subset
    rows = []
    for band, lab in BANDS:
        name = f"{band}__y_cp300__paper__player_purged"
        if name not in out:
            continue
        r = out[name]
        c = r["contrasts"]
        f3 = lambda x: f"{x*1000:+.1f}".replace("-", "$-$")
        cell = lambda k: f"{f3(c[k]['delta'])} [{f3(c[k]['ci'][0])}, {f3(c[k]['ci'][1])}]"
        rows.append(f"{lab} & {100*r['share_critical']:.1f}\\% & {100*r['share_of_positives_in_critical']:.1f}\\% & "
                    f"{r['auc']['DBWS']:.4f} & {cell('STACK_CTX-STACK')} & {cell('DBWS-STACK_CTX')} & {cell('A3-DBWS')} \\\\")
    tex = r"""\begin{table}[h]
\caption{Robustness to the definitional link between $g$ and the cp300 label. Plies with $g\geq300$\,cp (where every non-best move is a blunder by construction) are removed and all methods are re-evaluated on the remaining plies. $\Delta$AUC in units of $10^{-3}$ with 95\% player-cluster bootstrap CIs.}\label{tab:criticality}
\footnotesize\setlength{\tabcolsep}{3pt}%
\begin{tabular}{@{}lcccccc@{}}
\toprule
Band & Plies $g\geq300$ & Blunders $g\geq300$ & DBWS AUC & STACK\_CTX$-$STACK & DBWS$-$STACK\_CTX & A3$-$DBWS \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular}
\end{table}
"""
    with open(os.path.join(OUT, "tables", "criticality.tex"), "w", encoding="utf8") as fh:
        fh.write(tex)
    print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=300)
    main(ap.parse_args().B)
