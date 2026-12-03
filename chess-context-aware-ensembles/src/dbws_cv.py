"""
dbws_cv.py — one cross-validated run of the DBWS family + the baselines a
journal reviewer will ask for, saving row-level out-of-fold predictions so
that every downstream statistic (bootstrap CIs, calibration, disagreement,
game-length, leakage sensitivity, beta curves) is computed from ONE run.

Methods evaluated on the same outer folds
  LR, RF, HGB, MLP   single base models (best single model = the real bar)
  VOTE               soft voting (the paper's only baseline so far)
  STACK              classic stacking: LR on base-model logits (no context)
  STACK_CTX          stacking + additive context (log t, log g, log t*log g)
  DBWS               paper's STATIC DBWS: beta_i(t,g) * logit(p_i)
  A3                 paper's game-adaptive DBWS (HPs chosen by an inner
                     player-split on the outer TRAIN fold only)
  A3_STACK           the same game-adaptive update applied to plain STACK
                     -> isolates "adaptation" from "context weighting"

Splits
  player         GroupKFold on mover_username (paper)
  player_purged  same, but every training row whose game_id also appears
                 in the test fold is removed (the opponent's half of a test
                 game otherwise leaks into training: ~80% of games are split)
  player_purged_inner  as player_purged, and the inner OOF / A3-HP folds are
                 purged of validation games as well (robustness check)
  game           GroupKFold on game_id (conference-paper protocol)

Usage
  python dbws_cv.py --band 2700+ --label y_cp300 --features paper --split player_purged
  python dbws_cv.py --band 2700+ --sample-players 0.2 --n-inner 3   (quick test)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit as sp_logit
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from dbws_common import FEATURE_SETS, HERE, RESULTS_DIR, load_band  # [repo] RESULTS_DIR from config

EPS = 1e-6
BASE = ["LR", "RF", "HGB", "MLP"]
A3_GRID_LR = [0.005, 0.01, 0.02, 0.05, 0.1]
A3_GRID_SHRINK = [0.90, 0.95, 0.98, 1.0]
A3_WARMUP = 10


def safe_logit(p):
    return sp_logit(np.clip(p, EPS, 1 - EPS))


def make_base_models(seed=42):
    # identical hyper-parameters to the paper / conference version
    return {
        "LR": LogisticRegression(C=1.0, max_iter=1000, random_state=seed),
        "RF": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=seed, n_jobs=-1),
        "HGB": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=5, random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=seed),
    }


# ------------------------------------------------------------------ meta features
def meta_stack(P):
    return np.column_stack([safe_logit(P[:, k]) for k in range(P.shape[1])])


def meta_ctx(t, g):
    lt, lg = np.log1p(t), np.log1p(g)
    return np.column_stack([lt, lg, lt * lg])


def meta_dbws(P, t, g):
    lt, lg = np.log1p(t), np.log1p(g)
    cols = []
    for k in range(P.shape[1]):
        lp = safe_logit(P[:, k])
        cols += [lp, lp * lt, lp * lg, lp * lt * lg]
    return np.column_stack(cols)


# ------------------------------------------------------------------ A3 (vectorised)
class GameIndex:
    """Pre-computes a (n_games x max_len) row index so A3 runs across all games
    simultaneously, stepping through within-game move order."""

    def __init__(self, game_ids, ply):
        order = np.lexsort((ply, game_ids))
        g_sorted = game_ids[order]
        _, start, counts = np.unique(g_sorted, return_index=True, return_counts=True)
        G, L = len(counts), counts.max()
        pos = np.arange(len(order)) - np.repeat(start, counts)
        gidx = np.repeat(np.arange(G), counts)
        self.idx = -np.ones((G, L), dtype=np.int64)
        self.idx[gidx, pos] = order
        self.L = L


def a3_predict(X, y, gi: GameIndex, w, b, lr, shrink, warmup=A3_WARMUP):
    preds = np.zeros(len(y))
    delta = np.zeros((gi.idx.shape[0], X.shape[1]))
    for l in range(gi.L):
        rows_all = gi.idx[:, l]
        act = rows_all >= 0
        rows = rows_all[act]
        Xr = X[rows]
        z = np.clip(np.einsum("ij,ij->i", Xr, w + delta[act]) + b, -15, 15)
        p = expit(z)
        preds[rows] = p
        if l >= warmup:
            delta[act] = shrink * delta[act] + lr * (y[rows] - p)[:, None] * Xr
    return preds


def _purge(tr, va, game_ids):
    """Drop inner-training rows whose game also has rows in the inner validation fold."""
    if game_ids is None:
        return tr
    return tr[~np.isin(game_ids[tr], np.unique(game_ids[va]))]


def select_a3_hparams(Xs, y, groups, game_ids, ply, purge_inner=False):
    """Inner 2-fold player split on the OUTER TRAIN data only."""
    scores = {(a, s): [] for a in A3_GRID_LR for s in A3_GRID_SHRINK}
    for tr, va in GroupKFold(n_splits=2).split(Xs, y, groups):
        if purge_inner:
            tr = _purge(tr, va, game_ids)
        m = LogisticRegression(C=1.0, max_iter=2000).fit(Xs[tr], y[tr])
        gi = GameIndex(game_ids[va], ply[va])
        for a in A3_GRID_LR:
            for s in A3_GRID_SHRINK:
                p = a3_predict(Xs[va], y[va], gi, m.coef_[0], m.intercept_[0], a, s)
                scores[(a, s)].append(roc_auc_score(y[va], p))
    best = max(scores, key=lambda k: np.mean(scores[k]))
    return best, {f"{k[0]}_{k[1]}": float(np.mean(v)) for k, v in scores.items()}


# ------------------------------------------------------------------ helpers
def metrics(y, p):
    return {
        "auc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
        "logloss": float(log_loss(y, np.clip(p, EPS, 1 - EPS))),
        "brier": float(brier_score_loss(y, p)),
    }


def fit_predict_base(Xtr, ytr, Xte, n_inner, groups_tr, games_tr=None):
    """Returns (OOF probs on train, probs on test), each (n, 4).
    If games_tr is given, inner training folds are purged of validation games."""
    oof = np.zeros((len(ytr), len(BASE)))
    for tr, va in GroupKFold(n_splits=n_inner).split(Xtr, ytr, groups_tr):
        tr = _purge(tr, va, games_tr)
        for k, (name, mdl) in enumerate(make_base_models().items()):
            oof[va, k] = clone(mdl).fit(Xtr[tr], ytr[tr]).predict_proba(Xtr[va])[:, 1]
    te = np.zeros((Xte.shape[0], len(BASE)))
    for k, (name, mdl) in enumerate(make_base_models().items()):
        te[:, k] = clone(mdl).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return oof, te


def run(band, label, fset, split, n_outer=5, n_inner=5, sample_players=None, tag=None):
    t0 = time.time()
    name = tag or f"{band.replace('+', 'plus')}__{label}__{fset}__{split}"
    if sample_players:
        name += f"__s{sample_players}"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_json = os.path.join(RESULTS_DIR, name + ".json")
    out_pq = os.path.join(RESULTS_DIR, name + "__oof.parquet")
    if os.path.exists(out_json):
        print(f"[skip] {name} exists")
        return

    df = load_band(band, sample_players)
    feats = FEATURE_SETS[fset]
    X_raw = df[feats].values.astype(np.float64)
    y = df[label].values.astype(int)
    t = df["clock_before_move_s"].values.astype(float)
    g = df["gap_clipped"].values.astype(float)
    players = df["mover_username"].values
    games = df["game_id"].values
    ply = df["ply"].values
    print(f"[{name}] n={len(df):,} players={len(set(players)):,} pos_rate={y.mean():.4f} feats={len(feats)}", flush=True)

    outer_groups = games if split == "game" else players
    methods = BASE + ["VOTE", "STACK", "STACK_CTX", "DBWS", "A3", "A3_STACK"]
    oof = {m: np.full(len(y), np.nan) for m in methods}
    fold_of = np.full(len(y), -1)
    fold_info = []

    for f, (tr, te) in enumerate(GroupKFold(n_splits=n_outer).split(X_raw, y, outer_groups)):
        tf = time.time()
        n_tr_before = len(tr)
        purge_inner = split == "player_purged_inner"
        if split in ("player_purged", "player_purged_inner"):
            test_games = set(games[te])
            tr = tr[~np.isin(games[tr], list(test_games))]
        fold_of[te] = f
        scaler = StandardScaler().fit(X_raw[tr])
        Xtr, Xte = scaler.transform(X_raw[tr]), scaler.transform(X_raw[te])
        inner_groups = games[tr] if split == "game" else players[tr]
        P_oof, P_te = fit_predict_base(Xtr, y[tr], Xte, n_inner, inner_groups,
                                       games[tr] if purge_inner else None)

        for k, m in enumerate(BASE):
            oof[m][te] = P_te[:, k]
        oof["VOTE"][te] = P_te.mean(1)

        # STACK
        S_tr, S_te = meta_stack(P_oof), meta_stack(P_te)
        stack = LogisticRegression(C=1.0, max_iter=2000).fit(S_tr, y[tr])
        oof["STACK"][te] = stack.predict_proba(S_te)[:, 1]
        # STACK + additive context
        C_tr = np.column_stack([S_tr, meta_ctx(t[tr], g[tr])])
        C_te = np.column_stack([S_te, meta_ctx(t[te], g[te])])
        sc = LogisticRegression(C=1.0, max_iter=2000).fit(C_tr, y[tr])
        oof["STACK_CTX"][te] = sc.predict_proba(C_te)[:, 1]
        # DBWS STATIC (unscaled, as in the paper -> interpretable betas)
        D_tr, D_te = meta_dbws(P_oof, t[tr], g[tr]), meta_dbws(P_te, t[te], g[te])
        dbws = LogisticRegression(C=1.0, max_iter=3000).fit(D_tr, y[tr])
        oof["DBWS"][te] = dbws.predict_proba(D_te)[:, 1]

        # A3 on scaled DBWS meta-features (as in paper), HPs from inner split
        ms = StandardScaler().fit(D_tr)
        Ds_tr, Ds_te = ms.transform(D_tr), ms.transform(D_te)
        (a3_lr, a3_sh), a3_grid = select_a3_hparams(Ds_tr, y[tr], players[tr], games[tr], ply[tr], purge_inner)
        dbs = LogisticRegression(C=1.0, max_iter=3000).fit(Ds_tr, y[tr])
        gi_te = GameIndex(games[te], ply[te])
        oof["A3"][te] = a3_predict(Ds_te, y[te], gi_te, dbs.coef_[0], dbs.intercept_[0], a3_lr, a3_sh)
        # A3 applied to plain stacking (no context) with the same HP rule
        ss = StandardScaler().fit(S_tr)
        Ss_tr, Ss_te = ss.transform(S_tr), ss.transform(S_te)
        (s_lr, s_sh), _ = select_a3_hparams(Ss_tr, y[tr], players[tr], games[tr], ply[tr], purge_inner)
        sts = LogisticRegression(C=1.0, max_iter=2000).fit(Ss_tr, y[tr])
        oof["A3_STACK"][te] = a3_predict(Ss_te, y[te], gi_te, sts.coef_[0], sts.intercept_[0], s_lr, s_sh)

        fm = {m: metrics(y[te], oof[m][te]) for m in methods}
        fold_info.append({
            "fold": f, "n_train": int(len(tr)), "n_train_before_purge": int(n_tr_before),
            "n_test": int(len(te)), "metrics": fm,
            "dbws_coef": dbws.coef_[0].tolist(), "dbws_intercept": float(dbws.intercept_[0]),
            "stack_coef": stack.coef_[0].tolist(),
            "a3_hp": [a3_lr, a3_sh], "a3_stack_hp": [s_lr, s_sh], "a3_inner_grid": a3_grid,
            "g_mean_train": float(g[tr].mean()), "seconds": time.time() - tf,
        })
        print(f"  fold {f}: " + " ".join(f"{m}={fm[m]['auc']:.4f}" for m in methods)
              + f"  a3hp=({a3_lr},{a3_sh})  [{time.time() - tf:.0f}s]", flush=True)

    P = np.column_stack([oof[m] for m in BASE])
    out = pd.DataFrame({
        "y": y.astype(np.int8), "player": players, "game_id": games, "ply": ply,
        "game_len": df["game_len"].values, "t": t, "g": g, "abs_eval": df["abs_eval"].values,
        "fold": fold_of, "disagreement": P.std(1),
        **{f"p_{m}": oof[m].astype(np.float32) for m in methods},
    })
    out.to_parquet(out_pq, index=False)
    summary = {
        "name": name, "band": band, "label": label, "features": fset, "feature_list": feats,
        "split": split, "n_outer": n_outer, "n_inner": n_inner, "sample_players": sample_players,
        "n_rows": int(len(y)), "n_players": int(len(set(players))), "pos_rate": float(y.mean()),
        "pooled": {m: metrics(y, oof[m]) for m in methods},
        "fold_mean": {m: {k: float(np.mean([fi["metrics"][m][k] for fi in fold_info]))
                          for k in ["auc", "ap", "logloss", "brier"]} for m in methods},
        "folds": fold_info, "seconds": time.time() - t0,
    }
    with open(out_json, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"[{name}] done in {time.time() - t0:.0f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", required=True)
    ap.add_argument("--label", default="y_cp300")
    ap.add_argument("--features", default="paper", choices=list(FEATURE_SETS))
    ap.add_argument("--split", default="player_purged", choices=["player", "player_purged", "player_purged_inner", "game"])
    ap.add_argument("--n-outer", type=int, default=5)
    ap.add_argument("--n-inner", type=int, default=5)
    ap.add_argument("--sample-players", type=float, default=None)
    a = ap.parse_args()
    run(a.band, a.label, a.features, a.split, a.n_outer, a.n_inner, a.sample_players)
