"""
dbws_analyze.py — turns the saved out-of-fold predictions into the
statistics, tables (LaTeX) and figures for the revised manuscript.

All uncertainty statements use a PLAYER-CLUSTER Poisson bootstrap of the
pooled out-of-fold predictions (B resamples of players, every row of a
resampled player keeps the player's weight), which respects the
within-player dependence that a row-level bootstrap or a fold-level t-test
would ignore.

  python dbws_analyze.py            # analyse everything found in results/
  python dbws_analyze.py --B 200    # faster
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit, logit as sp_logit  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from dbws_common import HERE, RESULTS_DIR, ANALYSIS_DIR  # noqa: E402  [repo]

warnings.filterwarnings("ignore")
RES = RESULTS_DIR  # [repo]
OUT = ANALYSIS_DIR  # [repo]
FIG = os.path.join(OUT, "figures")
TAB = os.path.join(OUT, "tables")
BASE = ["LR", "RF", "HGB", "MLP"]
METHODS = BASE + ["VOTE", "STACK", "STACK_CTX", "DBWS", "A3", "A3_STACK"]
BAND_ORDER = ["1700-2200", "2201-2700", "2700+"]
# (A, B) -> report AUC(A) - AUC(B)
CONTRASTS = [
    ("DBWS", "HGB"), ("DBWS", "VOTE"), ("STACK", "VOTE"), ("DBWS", "STACK"),
    ("STACK_CTX", "STACK"), ("DBWS", "STACK_CTX"), ("A3", "DBWS"),
    ("A3_STACK", "STACK"), ("A3", "A3_STACK"),
]


# ---------------------------------------------------------------- fast weighted AUC
class AUCPrep:
    """Sort once; afterwards a weighted AUC is two bincounts (O(n))."""

    def __init__(self, p, y, cluster):
        o = np.argsort(p, kind="mergesort")
        ps = p[o]
        self.gid = np.concatenate([[0], np.cumsum(ps[1:] != ps[:-1])])
        self.ng = self.gid[-1] + 1
        self.y = y[o].astype(float)
        self.cl = cluster[o]

    def auc(self, wc=None):
        w = np.ones_like(self.y) if wc is None else wc[self.cl]
        pos = np.bincount(self.gid, w * self.y, minlength=self.ng)
        neg = np.bincount(self.gid, w * (1 - self.y), minlength=self.ng)
        cneg = np.cumsum(neg) - neg
        return float((pos * (cneg + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def bootstrap_aucs(df, methods, B, seed=0, mask=None):
    d = df if mask is None else df[mask]
    cl, ncl = pd.factorize(d["player"])
    ncl = len(ncl)
    y = d["y"].values
    preps = {m: AUCPrep(d[f"p_{m}"].values.astype(float), y, cl) for m in methods}
    point = {m: preps[m].auc() for m in methods}
    rng = np.random.RandomState(seed)
    boots = {m: np.empty(B) for m in methods}
    for b in range(B):
        wc = rng.poisson(1.0, ncl).astype(float)
        for m in methods:
            boots[m][b] = preps[m].auc(wc)
    return point, boots


def ci(arr, lo=2.5, hi=97.5):
    return float(np.percentile(arr, lo)), float(np.percentile(arr, hi))


def ece(y, p, bins=15):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    e = 0.0
    for k in range(bins):
        m = idx == k
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


# ---------------------------------------------------------------- per-run analysis
def analyse_run(name, B):
    js = json.load(open(os.path.join(RES, name + ".json")))
    df = pd.read_parquet(os.path.join(RES, name + "__oof.parquet"))
    methods = [m for m in METHODS if f"p_{m}" in df]
    res = {"name": name, "band": js["band"], "label": js["label"], "features": js["features"],
           "split": js["split"], "n_rows": js["n_rows"], "n_players": js["n_players"],
           "pos_rate": js["pos_rate"], "fold_mean": js["fold_mean"]}

    # 1) pooled AUC + CI and paired contrasts
    point, boots = bootstrap_aucs(df, methods, B)
    res["auc"] = {m: {"auc": point[m], "ci": ci(boots[m])} for m in methods}
    res["contrasts"] = {}
    for a, b in CONTRASTS:
        if a in boots and b in boots:
            dlt = boots[a] - boots[b]
            res["contrasts"][f"{a}-{b}"] = {
                "delta": point[a] - point[b], "ci": ci(dlt),
                "p_le_0": float((dlt <= 0).mean()),
                "folds_won": int(sum(fi["metrics"][a]["auc"] > fi["metrics"][b]["auc"] for fi in js["folds"])),
            }
    # 2) calibration
    y = df["y"].values
    res["calibration"] = {m: {"brier": float(np.mean((df[f"p_{m}"] - y) ** 2)),
                              "ece": ece(y, df[f"p_{m}"].values)} for m in methods}
    # 3) disagreement quintiles (gain vs VOTE and vs STACK, with CIs)
    q = pd.qcut(df["disagreement"], 5, labels=False, duplicates="drop")
    res["disagreement"] = []
    for k in sorted(q.unique()):
        mask = (q == k).values
        pt, bt = bootstrap_aucs(df, ["VOTE", "STACK", "DBWS", "A3"], max(B // 4, 100), seed=k + 1, mask=mask)
        res["disagreement"].append({
            "q": int(k), "n": int(mask.sum()), "pos_rate": float(y[mask].mean()),
            "auc": pt,
            "dbws_vs_vote": [pt["DBWS"] - pt["VOTE"], *ci(bt["DBWS"] - bt["VOTE"])],
            "a3_vs_vote": [pt["A3"] - pt["VOTE"], *ci(bt["A3"] - bt["VOTE"])],
            "dbws_vs_stack": [pt["DBWS"] - pt["STACK"], *ci(bt["DBWS"] - bt["STACK"])],
            "a3_vs_stack": [pt["A3"] - pt["STACK"], *ci(bt["A3"] - bt["STACK"])],
        })
    # 4) A3 gain vs game length
    edges = [0, 60, 80, 100, 1000]
    gl = pd.cut(df["game_len"], edges, labels=False)
    res["game_length"] = []
    for k in range(len(edges) - 1):
        mask = (gl == k).values
        if mask.sum() < 1000:
            continue
        pt, bt = bootstrap_aucs(df, ["DBWS", "A3", "STACK", "A3_STACK"], max(B // 4, 100), seed=100 + k, mask=mask)
        res["game_length"].append({
            "range": f"{edges[k]}-{edges[k + 1]}", "n": int(mask.sum()),
            "a3_vs_dbws": [pt["A3"] - pt["DBWS"], *ci(bt["A3"] - bt["DBWS"])],
            "a3stack_vs_stack": [pt["A3_STACK"] - pt["STACK"], *ci(bt["A3_STACK"] - bt["STACK"])],
        })
    # 5) beta curves (player-cluster bootstrap of the DBWS meta-model fitted on
    #    the pooled OOF base predictions) + collinearity diagnostics
    if js["features"] in ("paper", "full") and js["split"] == "player_purged":
        res["beta"] = beta_curves(df, B=min(B, 100))
    return res


def beta_curves(df, B=100, seed=0):
    P = np.column_stack([df[f"p_{m}"].values for m in BASE]).astype(float)
    L = sp_logit(np.clip(P, 1e-6, 1 - 1e-6))
    y = df["y"].values
    lt, lg = np.log1p(df["t"].values), np.log1p(df["g"].values)
    X = np.column_stack([c for k in range(4) for c in (L[:, k], L[:, k] * lt, L[:, k] * lg, L[:, k] * lt * lg)])
    corr = np.corrcoef(L.T)
    cond = float(np.linalg.cond(np.corrcoef(X.T)))
    t_grid = np.array([1, 2.5, 5, 7.5, 10, 15, 20, 30, 45, 60, 90, 120], float)
    g_med = float(np.median(df["g"]))
    V = lambda tv, gv: np.array([1.0, np.log1p(tv), np.log1p(gv), np.log1p(tv) * np.log1p(gv)])  # noqa: E731

    def betas(coef):
        return np.array([[coef[4 * k:4 * k + 4] @ V(tv, g_med) for tv in t_grid] for k in range(4)])

    full = LogisticRegression(C=1.0, max_iter=3000).fit(X, y)
    b0 = betas(full.coef_[0])
    cl, ncl = pd.factorize(df["player"])
    rng = np.random.RandomState(seed)
    bs = []
    sub = rng.rand(len(y)) < min(1.0, 600_000 / len(y))  # speed: fixed row subsample, players resampled
    for _ in range(B):
        w = rng.poisson(1.0, len(ncl)).astype(float)[cl]
        m = LogisticRegression(C=1.0, max_iter=2000).fit(X[sub], y[sub], sample_weight=w[sub])
        bs.append(betas(m.coef_[0]))
    bs = np.array(bs)
    shift = bs[:, :, t_grid.tolist().index(60)] - bs[:, :, t_grid.tolist().index(2.5)]
    return {
        "t_grid": t_grid.tolist(), "g_median": g_med,
        "beta": {BASE[k]: b0[k].tolist() for k in range(4)},
        "beta_lo": {BASE[k]: np.percentile(bs[:, k], 2.5, axis=0).tolist() for k in range(4)},
        "beta_hi": {BASE[k]: np.percentile(bs[:, k], 97.5, axis=0).tolist() for k in range(4)},
        "shift_60_vs_2.5": {BASE[k]: [float(b0[k][t_grid.tolist().index(60)] - b0[k][t_grid.tolist().index(2.5)]),
                                      *ci(shift[:, k])] for k in range(4)},
        "logit_corr": corr.tolist(), "meta_condition_number": cond,
    }


# ---------------------------------------------------------------- figures
def fig_beta(results):
    rs = [r for r in results if "beta" in r and r["label"] == "y_cp300" and r["features"] == "paper"]
    rs += [r for r in results if "beta" in r and r["label"] == "y_wp" and r["features"] == "paper"]
    for lab in ["y_cp300", "y_wp"]:
        sel = sorted([r for r in rs if r["label"] == lab], key=lambda r: BAND_ORDER.index(r["band"]))
        if not sel:
            continue
        fig, axes = plt.subplots(1, len(sel), figsize=(4.2 * len(sel), 3.4), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, r in zip(axes, sel):
            bt = r["beta"]
            t = np.array(bt["t_grid"])
            for m, c in zip(BASE, ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]):
                ax.plot(t, bt["beta"][m], color=c, label=m, lw=1.8)
                ax.fill_between(t, bt["beta_lo"][m], bt["beta_hi"][m], color=c, alpha=0.18, lw=0)
            ax.set_xscale("log")
            ax.axhline(0, color="grey", lw=0.6, ls="--")
            ax.set_title(r["band"])
            ax.set_xlabel("remaining clock time t (s, log scale)")
        axes[0].set_ylabel(r"effective weight $\beta_i(t,\tilde g)$")
        axes[-1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"beta_curves_{lab}.pdf"))
        fig.savefig(os.path.join(FIG, f"beta_curves_{lab}.png"), dpi=200)
        plt.close(fig)


def fig_disagreement(results, label="y_cp300", fs="paper"):
    sel = sorted([r for r in results if r["label"] == label and r["features"] == fs and r["split"] == "player_purged"],
                 key=lambda r: BAND_ORDER.index(r["band"]))
    if not sel:
        return
    fig, axes = plt.subplots(1, len(sel), figsize=(4.2 * len(sel), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, sel):
        x = np.arange(len(r["disagreement"]))
        for j, (key, lab, c) in enumerate([("dbws_vs_vote", "DBWS − VOTE", "#4C72B0"),
                                            ("dbws_vs_stack", "DBWS − STACK", "#C44E52"),
                                            ("a3_vs_stack", "A3 − STACK", "#55A868")]):
            v = np.array([d[key] for d in r["disagreement"]])
            ax.errorbar(x + (j - 1) * 0.22, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
                        fmt="o", color=c, label=lab, capsize=2, ms=4)
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Q{k + 1}" for k in x])
        ax.set_title(r["band"])
        ax.set_xlabel("base-model disagreement quintile")
    axes[0].set_ylabel("ΔAUC (95% player-bootstrap CI)")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"disagreement_{label}_{fs}.pdf"))
    fig.savefig(os.path.join(FIG, f"disagreement_{label}_{fs}.png"), dpi=200)
    plt.close(fig)


def fig_calibration(name):
    df = pd.read_parquet(os.path.join(RES, name + "__oof.parquet"))
    fig, ax = plt.subplots(figsize=(4, 4))
    for m in ["HGB", "VOTE", "DBWS", "A3"]:
        p = df[f"p_{m}"].values
        q = pd.qcut(p, 20, labels=False, duplicates="drop")
        g = pd.DataFrame({"p": p, "y": df["y"].values, "q": q}).groupby("q").mean()
        ax.plot(g["p"], g["y"], marker="o", ms=3, label=m)
    lim = ax.get_xlim()[1]
    ax.plot([0, lim], [0, lim], color="grey", ls="--", lw=0.7)
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed blunder rate")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"calibration_{name}.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- LaTeX tables
def fmt_ci(d, nd=4):
    return f"{d['delta']:+.{nd}f} [{d['ci'][0]:+.{nd}f}, {d['ci'][1]:+.{nd}f}]"


def tab_main(results, label, fs, fname, caption):
    sel = sorted([r for r in results if r["label"] == label and r["features"] == fs and r["split"] == "player_purged"],
                 key=lambda r: BAND_ORDER.index(r["band"]))
    if not sel:
        return
    cols = ["HGB", "VOTE", "STACK", "STACK_CTX", "DBWS", "A3_STACK", "A3"]
    lines = [r"\begin{table}[h]", rf"\caption{{{caption}}}\label{{tab:{fname}}}",
             r"\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", r"\toprule",
             "Band & " + " & ".join(c.replace("_", r"\_") for c in cols) + r" \\", r"\midrule"]
    for r in sel:
        best = max(cols, key=lambda c: r["auc"][c]["auc"])
        cells = [(rf"\textbf{{{r['auc'][c]['auc']:.4f}}}" if c == best else f"{r['auc'][c]['auc']:.4f}") for c in cols]
        lines.append(f"{r['band']} & " + " & ".join(cells) + r" \\")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table}"]
    # contrasts table
    con = ["STACK-VOTE", "DBWS-STACK", "STACK_CTX-STACK", "DBWS-STACK_CTX", "A3_STACK-STACK", "A3-DBWS", "A3-A3_STACK"]
    lines += ["", r"\begin{table}[h]",
              rf"\caption{{Paired $\Delta$AUC with 95\% player-cluster bootstrap CIs ({caption.split('(')[-1].rstrip(')') if '(' in caption else fs})}}\label{{tab:{fname}-contrasts}}",
              r"\begin{tabular}{@{}l" + "c" * len(sel) + "@{}}", r"\toprule",
              "Contrast & " + " & ".join(r["band"] for r in sel) + r" \\", r"\midrule"]
    for c in con:
        lines.append(c.replace("_", r"\_").replace("-", r" $-$ ") + " & " +
                     " & ".join(fmt_ci(r["contrasts"][c]) if c in r["contrasts"] else "--" for r in sel) + r" \\")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, fname + ".tex"), "w", encoding="utf-8").write("\n".join(lines))


def summary_markdown(results):
    L = ["# DBWS v2 — automatic results summary\n"]
    for r in sorted(results, key=lambda r: (r["label"], r["features"], r["split"], BAND_ORDER.index(r["band"]))):
        L.append(f"## {r['name']}\n")
        L.append(f"n={r['n_rows']:,}  players={r['n_players']:,}  positive rate={r['pos_rate']:.4f}\n")
        L.append("| method | AUC | 95% CI | Brier | ECE |\n|---|---|---|---|---|")
        for m, v in r["auc"].items():
            c = r["calibration"][m]
            L.append(f"| {m} | {v['auc']:.4f} | [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] | {c['brier']:.5f} | {c['ece']:.5f} |")
        L.append("\n| contrast | ΔAUC | 95% CI | P(Δ≤0) | folds won |\n|---|---|---|---|---|")
        for k, v in r["contrasts"].items():
            L.append(f"| {k} | {v['delta']:+.4f} | [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] | {v['p_le_0']:.3f} | {v['folds_won']}/5 |")
        L.append("\nDisagreement quintiles (ΔAUC, 95% CI):\n\n| Q | n | pos | DBWS−VOTE | DBWS−STACK | A3−STACK |\n|---|---|---|---|---|---|")
        for d in r["disagreement"]:
            f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}]"  # noqa: E731
            L.append(f"| Q{d['q'] + 1} | {d['n']:,} | {d['pos_rate']:.3f} | {f(d['dbws_vs_vote'])} | {f(d['dbws_vs_stack'])} | {f(d['a3_vs_stack'])} |")
        L.append("\nGame length (ΔAUC, 95% CI):\n\n| plies | n | A3−DBWS | A3_STACK−STACK |\n|---|---|---|---|")
        for d in r["game_length"]:
            f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}]"  # noqa: E731
            L.append(f"| {d['range']} | {d['n']:,} | {f(d['a3_vs_dbws'])} | {f(d['a3stack_vs_stack'])} |")
        if "beta" in r:
            L.append("\nβ shift (t=60s minus t=2.5s, at median g), 95% CI:\n")
            for m, v in r["beta"]["shift_60_vs_2.5"].items():
                L.append(f"- {m}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
            L.append(f"- meta-feature condition number: {r['beta']['meta_condition_number']:.1f}")
            L.append(f"- base-logit correlation matrix: {np.round(np.array(r['beta']['logit_corr']), 3).tolist()}")
        L.append("")
    open(os.path.join(OUT, "RESULTS_SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L))


def main(B):
    for d in (OUT, FIG, TAB):
        os.makedirs(d, exist_ok=True)
    cache = os.path.join(OUT, "analysis_cache.json")
    done = json.load(open(cache)) if os.path.exists(cache) else {}
    names = [os.path.basename(p)[:-5] for p in glob.glob(os.path.join(RES, "*.json"))]
    for n in sorted(names):
        if n in done or not os.path.exists(os.path.join(RES, n + "__oof.parquet")):
            continue
        print("analysing", n, flush=True)
        done[n] = analyse_run(n, B)
        json.dump(done, open(cache, "w"), indent=1)
    results = [r for r in done.values() if "__s" not in r["name"]] or list(done.values())
    fig_beta(results)
    for lab, fs in [("y_cp300", "paper"), ("y_wp", "paper"), ("y_wp", "full")]:
        fig_disagreement(results, lab, fs)
    for lab, fs, cap in [
        ("y_cp300", "paper", "Pooled out-of-fold AUC, 300cp label, paper features (purged player-level CV)"),
        ("y_wp", "paper", "Pooled out-of-fold AUC, win-probability label, paper features (purged player-level CV)"),
        ("y_cp300", "hist", "Pooled out-of-fold AUC, 300cp label, paper + in-game history features"),
        ("y_cp300", "blind", "Pooled out-of-fold AUC, 300cp label, context-blind base models"),
        ("y_wp", "full", "Pooled out-of-fold AUC, win-probability label, all features"),
        ("y_wp", "hist", "Pooled out-of-fold AUC, win-probability label, paper + in-game history features"),
    ]:
        tab_main(results, lab, fs, f"main_{lab}_{fs}", cap)
    summary_markdown(list(done.values()))
    print("done ->", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=500)
    main(ap.parse_args().B)
