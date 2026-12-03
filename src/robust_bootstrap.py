"""
robust_bootstrap.py — sensitivity of the paired AUC contrasts to the clustering
scheme used in the bootstrap.

The main analysis resamples movers (player-cluster Poisson bootstrap). Plies of
the two players of a game are dependent, and player clusters intersect through
opponents. Here the same contrasts are recomputed with
  * game    : Poisson weights per game
  * twoway  : product weights w_mover * w_opponent (multiway / dyadic bootstrap;
              every game shares its two players' weights, so dependence through
              the game and through shared opponents is respected)
and compared with the player-cluster CIs.

  python robust_bootstrap.py --B 500
Writes analysis/robust_bootstrap.json and analysis/tables/robust_bootstrap.tex
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from dbws_common import CACHE_DIR, RESULTS_DIR, ANALYSIS_DIR  # [repo]

RES = RESULTS_DIR  # [repo]
OUT = ANALYSIS_DIR  # [repo]
BANDS = [("1700-2200", "1700--2200"), ("2201-2700", "2201--2700"), ("2700plus", "2700+")]
CONTRASTS = [("DBWS", "STACK"), ("STACK_CTX", "STACK"), ("DBWS", "STACK_CTX"), ("A3", "DBWS")]
METHODS = sorted({m for c in CONTRASTS for m in c})
SCHEMES = ["player", "game", "twoway"]


class RowAUC:
    """Weighted AUC with arbitrary row weights; sort once, O(n) per evaluation."""

    def __init__(self, p, y):
        self.o = np.argsort(p, kind="mergesort")
        ps = p[self.o]
        self.gid = np.concatenate([[0], np.cumsum(ps[1:] != ps[:-1])])
        self.ng = self.gid[-1] + 1
        self.y = y[self.o].astype(float)

    def auc(self, w=None):
        w = np.ones_like(self.y) if w is None else w[self.o]
        pos = np.bincount(self.gid, w * self.y, minlength=self.ng)
        neg = np.bincount(self.gid, w * (1 - self.y), minlength=self.ng)
        cneg = np.cumsum(neg) - neg
        return float((pos * (cneg + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main(B, seed=0):
    out = {}
    rows = []
    for band, lab in BANDS:
        name = f"{band}__y_cp300__paper__player_purged"
        df = pd.read_parquet(os.path.join(RES, name + "__oof.parquet"))
        cache = pd.read_parquet(os.path.join(CACHE_DIR, f"{band}.parquet"),
                                columns=["game_id", "ply", "mover_username", "opponent_username"])
        df = df.merge(cache, on=["game_id", "ply"], how="left", validate="one_to_one")
        assert (df["mover_username"] == df["player"]).all()
        players, _ = pd.factorize(pd.concat([df["mover_username"], df["opponent_username"]]))
        mov, opp = players[: len(df)], players[len(df):]
        npl = players.max() + 1
        gam, _ = pd.factorize(df["game_id"])
        ngm = gam.max() + 1
        y = df["y"].values
        prep = {m: RowAUC(df[f"p_{m}"].values.astype(float), y) for m in METHODS}
        point = {m: prep[m].auc() for m in METHODS}
        rng = np.random.RandomState(seed)
        boots = {s: {m: np.empty(B) for m in METHODS} for s in SCHEMES}
        for b in range(B):
            wp = rng.poisson(1.0, npl).astype(float)
            wg = rng.poisson(1.0, ngm).astype(float)
            W = {"player": wp[mov], "game": wg[gam], "twoway": wp[mov] * wp[opp]}
            for s in SCHEMES:
                for m in METHODS:
                    boots[s][m][b] = prep[m].auc(W[s])
        r = {}
        for a, c in CONTRASTS:
            k = f"{a}-{c}"
            r[k] = {"delta": point[a] - point[c]}
            for s in SCHEMES:
                d = boots[s][a] - boots[s][c]
                r[k][s] = {"ci": ci(d), "se": float(d.std(ddof=1))}
        out[band] = r
        print(band, json.dumps(r)[:900], flush=True)
        f = lambda x: f"{x * 1000:+.1f}".replace("-", "$-$")
        for k in ["DBWS-STACK", "STACK_CTX-STACK", "DBWS-STACK_CTX", "A3-DBWS"]:
            cells = " & ".join(f"[{f(r[k][s]['ci'][0])}, {f(r[k][s]['ci'][1])}]" for s in SCHEMES)
            rows.append(f"{lab} & {k.replace('_', chr(92) + '_').replace('-', '$-$')} & {f(r[k]['delta'])} & {cells} \\\\")
        rows.append(r"\addlinespace")
    with open(os.path.join(OUT, "robust_bootstrap.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    tex = (r"""\begin{table}[h]
\caption{Sensitivity of the paired contrasts to the bootstrap clustering scheme (cp300, paper features, purged split). $\Delta$AUC and 95\% CIs in units of $10^{-3}$; $B=""" + str(B) + r"""$. Player: Poisson weights per mover (main analysis); game: weights per game; two-way: product of the mover's and the opponent's weights.}\label{tab:robustboot}
\footnotesize\setlength{\tabcolsep}{3pt}%
\begin{tabular}{@{}llcccc@{}}
\toprule
Band & Contrast & $\Delta$ & Player & Game & Two-way \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\botrule
\end{tabular}
\end{table}
""")
    with open(os.path.join(OUT, "tables", "robust_bootstrap.tex"), "w", encoding="utf8") as fh:
        fh.write(tex)
    print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=500)
    main(ap.parse_args().B)
