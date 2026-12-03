"""
300cp VERSION — same comprehensive run as overnight_full_run.py, but using
the 300cp blunder threshold (matching the original SIU2026 paper's
definition) instead of 150cp.

is_blunder_300 = (cp_loss >= 300), computed fresh from the cp_loss column
already in the dataset — no need to rescan anything with Stockfish.

Outputs go to SEPARATE directories from the 150cp run, so both sets of
results are preserved for the threshold-sensitivity comparison in the
paper.

Run in Colab (Drive already mounted).
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from scipy.special import expit, logit as sp_logit

FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path
IN_PATH = f"{FEATURES_DIR}/master_dataset_with_folds.parquet"
RESULTS_DIR = f"{FEATURES_DIR}/ablation_results_final_300cp"
FIGURES_DIR = f"{FEATURES_DIR}/figures_300cp"

BLUNDER_THRESHOLD_CP = 300  # <-- the only substantive change from the 150cp run

BANDS = ["1700-2200", "2201-2700", "2700+"]
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 5
EPS = 1e-6
BASE_MODEL_NAMES = ["LR", "RF", "HGB", "MLP"]
REGIMES = {"<5s": 2.5, "5-10s": 7.5, "10-30s": 20, ">30s": 60}
N_DISAGREEMENT_BUCKETS = 5

WARMUP_PLY_A3 = 10
A3_LEARNING_RATE = 0.01
A3_DELTA_SHRINKAGE = 0.98
A1_BATCH_SIZE = 2000
A1_N_EPOCHS = 10
A1_ALPHA = 1e-3
PRIOR_VARIANCE_A2 = 1.0


def safe_logit(p):
    return sp_logit(np.clip(p, EPS, 1 - EPS))


def make_base_models(seed):
    return {
        "LR": LogisticRegression(C=1.0, max_iter=1000, random_state=seed),
        "RF": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=seed, n_jobs=-1),
        "HGB": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=5, random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=seed),
    }


def build_meta_features(base_probs, t, g):
    log_t = np.log1p(t)
    log_g = np.log1p(g)
    cols = []
    for name in BASE_MODEL_NAMES:
        p = base_probs[name]
        lp = safe_logit(p)
        cols.extend([lp, lp * log_t, lp * log_g, lp * log_t * log_g])
    return np.column_stack(cols)


def get_oof_base_predictions(X, y, groups):
    n = len(y)
    oof = {name: np.zeros(n) for name in BASE_MODEL_NAMES}
    inner_gkf = GroupKFold(n_splits=N_INNER_FOLDS)
    for tr_idx, va_idx in inner_gkf.split(X, y, groups=groups):
        models = make_base_models(seed=42)
        for name, model in models.items():
            m = clone(model)
            m.fit(X[tr_idx], y[tr_idx])
            oof[name][va_idx] = m.predict_proba(X[va_idx])[:, 1]
    return oof


def eval_predictions(y_true, p_pred):
    return {
        "auc": float(roc_auc_score(y_true, p_pred)),
        "ap": float(average_precision_score(y_true, p_pred)),
        "logloss": float(log_loss(y_true, p_pred)),
    }


def beta_table(coefs_flat, g_mean):
    log_g_mean = np.log1p(g_mean)
    table = {}
    for k, name in enumerate(BASE_MODEL_NAMES):
        a_i, b_i, c_i, d_i = coefs_flat[4*k:4*k+4]
        table[name] = {}
        for regime_name, t_val in REGIMES.items():
            log_t_val = np.log1p(t_val)
            beta = a_i + b_i * log_t_val + c_i * log_g_mean + d_i * log_t_val * log_g_mean
            table[name][regime_name] = float(beta)
    return table


def fit_static(X_meta_train, y_train):
    model = LogisticRegression(C=1.0, max_iter=2000)
    model.fit(X_meta_train, y_train)
    return model, model.coef_[0]


def fit_a1_online(X_meta_train, y_train, seed, meta_scaler):
    X_scaled = meta_scaler.transform(X_meta_train)
    model = SGDClassifier(loss="log_loss", penalty="l2", alpha=A1_ALPHA,
                           learning_rate="optimal", random_state=seed)
    n = len(y_train)
    rng = np.random.RandomState(seed)
    classes = np.array([0, 1])
    for epoch in range(A1_N_EPOCHS):
        order = rng.permutation(n)
        for start in range(0, n, A1_BATCH_SIZE):
            idx = order[start:start + A1_BATCH_SIZE]
            model.partial_fit(X_scaled[idx], y_train[idx], classes=classes)
    return model


def fit_a2_bayesian(X_meta_train, y_train, prior_variance=PRIOR_VARIANCE_A2):
    model = LogisticRegression(C=prior_variance, max_iter=2000)
    model.fit(X_meta_train, y_train)
    coefs = model.coef_[0]
    intercept = model.intercept_[0]
    z = X_meta_train @ coefs + intercept
    p_map = expit(z)
    W = p_map * (1 - p_map)
    XtWX = X_meta_train.T @ (X_meta_train * W[:, None])
    prior_precision = np.eye(X_meta_train.shape[1]) / prior_variance
    H = XtWX + prior_precision
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H)
    return model, coefs, cov


def beta_table_with_ci(coefs_flat, cov, g_mean, z_score=1.96):
    table = {}
    for k, name in enumerate(BASE_MODEL_NAMES):
        a_i, b_i, c_i, d_i = coefs_flat[4*k:4*k+4]
        block = cov[4*k:4*k+4, 4*k:4*k+4]
        table[name] = {}
        for regime_name, t_val in REGIMES.items():
            log_t_val = np.log1p(t_val)
            log_g_mean = np.log1p(g_mean)
            v = np.array([1.0, log_t_val, log_g_mean, log_t_val * log_g_mean])
            beta = float(v @ np.array([a_i, b_i, c_i, d_i]))
            var_beta = float(v @ block @ v)
            std_beta = float(np.sqrt(max(var_beta, 0)))
            table[name][regime_name] = {
                "beta": beta, "std": std_beta,
                "ci_low": beta - z_score * std_beta,
                "ci_high": beta + z_score * std_beta,
            }
    return table


def predict_a3_game_adaptive(static_coefs, static_intercept, X_meta_test, y_test,
                              game_ids_test, ply_test, warmup=WARMUP_PLY_A3,
                              lr=A3_LEARNING_RATE, shrinkage=A3_DELTA_SHRINKAGE):
    n = len(y_test)
    preds = np.zeros(n)
    df_order = pd.DataFrame({"game_id": game_ids_test, "ply": ply_test, "row": np.arange(n)})
    for game_id, group in df_order.groupby("game_id"):
        group = group.sort_values("ply")
        row_idx = group["row"].values
        delta = np.zeros_like(static_coefs)
        for i, ridx in enumerate(row_idx):
            coefs_now = static_coefs + delta
            z = np.clip(X_meta_test[ridx] @ coefs_now + static_intercept, -15, 15)
            p = expit(z)
            preds[ridx] = p
            if i >= warmup:
                grad = (y_test[ridx] - p) * X_meta_test[ridx]
                delta = shrinkage * delta + lr * grad
    return preds


def plot_beta_shift(beta_static_avg, band_name, out_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    regime_order = ["<5s", "5-10s", "10-30s", ">30s"]
    x = np.arange(len(regime_order))
    for name in BASE_MODEL_NAMES:
        y = [beta_static_avg[name][r] for r in regime_order]
        ax.plot(x, y, marker="o", label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(regime_order)
    ax.set_xlabel("Zaman rejimi")
    ax.set_ylabel("Efektif beta")
    ax.set_title(f"Beta kayması (300cp) — {band_name}")
    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_disagreement_gains(bucket_table, band_name, out_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = [f"B{i+1}" for i in range(len(bucket_table))]
    static_gains = [b["static_gain"] for b in bucket_table]
    a3_gains = [b["a3_gain"] for b in bucket_table]
    x = np.arange(len(labels))
    width = 0.35
    ax.bar(x - width/2, static_gains, width, label="STATIC gain")
    ax.bar(x + width/2, a3_gains, width, label="A3 gain")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Anlaşmazlık kutusu (düşükten yükseğe)")
    ax.set_ylabel("soft-voting üzerinden AUC kazancı")
    ax.set_title(f"Anlaşmazlığa göre DBWS katkısı (300cp) — {band_name}")
    ax.axhline(0, color="gray", linewidth=0.7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_band(band_name, df_all):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    safe_name = band_name.replace("+", "plus")
    result_path = f"{RESULTS_DIR}/{safe_name}_final_results_300cp.json"
    if os.path.exists(result_path):
        print(f"\n=== {band_name} === already has 300cp results, skipping.")
        return

    print(f"\n{'='*70}\n{band_name}  (threshold={BLUNDER_THRESHOLD_CP}cp)\n{'='*70}")
    df_band = df_all[(df_all["band"] == band_name) & (df_all["ply"] >= 20)].copy().reset_index(drop=True)

    # Recompute the target at the 300cp threshold from the existing cp_loss column
    df_band["is_blunder_300"] = (df_band["cp_loss"] >= BLUNDER_THRESHOLD_CP).astype(int)

    print(f"n={len(df_band):,}  players={df_band['mover_username'].nunique():,}  "
          f"blunder_rate(300cp)={100*df_band['is_blunder_300'].mean():.2f}%  "
          f"(vs 150cp={100*df_band['is_blunder'].mean():.2f}%)")

    z_cols = [
        "material_diff_mover_norm", "mobility_diff_mover", "king_danger_mover",
        "passed_pawns_diff_mover", "doubled_pawns_diff_mover", "move_number",
    ]
    df_band["avg_elo"] = (df_band["mover_elo"] + df_band["opponent_elo"]) / 2
    df_band["mover_is_white"] = (df_band["mover_color"] == "white").astype(int)
    z_cols += ["avg_elo", "mover_is_white"]
    model_input_cols = z_cols + [
        "log_t", "low_time_flag_5s", "low_time_flag_10s", "log_gap", "log_t_x_log_gap",
    ]

    X_z = df_band[model_input_cols].values
    t_all = df_band["clock_before_move_s"].values
    g_all = df_band["gap_clipped"].values
    y_all = df_band["is_blunder_300"].values  # <-- 300cp target
    groups_all = df_band["mover_username"].values
    game_ids_all = df_band["game_id"].values
    ply_all = df_band["ply"].values

    g_mean_global = g_all.mean()

    n = len(df_band)
    oof_vote = np.zeros(n)
    oof_static = np.zeros(n)
    oof_a3 = np.zeros(n)
    oof_disagreement = np.zeros(n)

    outer_gkf = GroupKFold(n_splits=N_OUTER_FOLDS)
    fold_metrics = {m: {"auc": [], "ap": [], "logloss": []}
                     for m in ["STATIC", "A1_online", "A2_bayesian", "A3_game_adaptive"]}
    beta_tables_static = []
    beta_tables_a2 = []

    for fold_i, (train_idx, test_idx) in enumerate(outer_gkf.split(X_z, y_all, groups=groups_all)):
        print(f"  --- Fold {fold_i} ---")
        # Base-feature scaler is fit ONLY on this fold's training rows — fixes the
        # scaler-before-split leakage flagged in code review. (Mathematically this
        # cannot change RF/HGB's splits — StandardScaler is a per-feature monotonic
        # affine transform and tree splits are rank-based — but it removes the
        # inconsistency with the paper's own leakage-rigor framing, and closes the
        # small real effect on LR/MLP.)
        fold_scaler = StandardScaler()
        X_train = fold_scaler.fit_transform(X_z[train_idx])
        X_test = fold_scaler.transform(X_z[test_idx])
        y_train, y_test = y_all[train_idx], y_all[test_idx]
        t_train, t_test = t_all[train_idx], t_all[test_idx]
        g_train, g_test = g_all[train_idx], g_all[test_idx]
        groups_train = groups_all[train_idx]
        game_ids_test = game_ids_all[test_idx]
        ply_test = ply_all[test_idx]

        oof_probs = get_oof_base_predictions(X_train, y_train, groups_train)
        test_probs = {}
        for name, model in make_base_models(seed=42).items():
            m = clone(model)
            m.fit(X_train, y_train)
            test_probs[name] = m.predict_proba(X_test)[:, 1]

        prob_matrix = np.column_stack([test_probs[name] for name in BASE_MODEL_NAMES])
        oof_disagreement[test_idx] = prob_matrix.std(axis=1)
        oof_vote[test_idx] = prob_matrix.mean(axis=1)

        X_meta_train = build_meta_features(oof_probs, t_train, g_train)
        X_meta_test = build_meta_features(test_probs, t_test, g_test)

        meta_scaler = StandardScaler()
        meta_scaler.fit(X_meta_train)
        X_meta_train_scaled = meta_scaler.transform(X_meta_train)
        X_meta_test_scaled = meta_scaler.transform(X_meta_test)

        static_model, static_coefs = fit_static(X_meta_train, y_train)
        p_static = static_model.predict_proba(X_meta_test)[:, 1]
        oof_static[test_idx] = p_static
        m = eval_predictions(y_test, p_static)
        for k in fold_metrics["STATIC"]:
            fold_metrics["STATIC"][k].append(m[k])
        beta_tables_static.append(beta_table(static_coefs, g_mean_global))

        a1_model = fit_a1_online(X_meta_train, y_train, seed=42 + fold_i, meta_scaler=meta_scaler)
        p_a1 = a1_model.predict_proba(X_meta_test_scaled)[:, 1]
        m = eval_predictions(y_test, p_a1)
        for k in fold_metrics["A1_online"]:
            fold_metrics["A1_online"][k].append(m[k])

        a2_model, a2_coefs, a2_cov = fit_a2_bayesian(X_meta_train, y_train)
        p_a2 = a2_model.predict_proba(X_meta_test)[:, 1]
        m = eval_predictions(y_test, p_a2)
        for k in fold_metrics["A2_bayesian"]:
            fold_metrics["A2_bayesian"][k].append(m[k])
        beta_tables_a2.append(beta_table_with_ci(a2_coefs, a2_cov, g_mean_global))

        static_model_scaled, static_coefs_scaled = fit_static(X_meta_train_scaled, y_train)
        p_a3 = predict_a3_game_adaptive(
            static_coefs_scaled, static_model_scaled.intercept_[0],
            X_meta_test_scaled, y_test, game_ids_test, ply_test)
        oof_a3[test_idx] = p_a3
        m = eval_predictions(y_test, p_a3)
        for k in fold_metrics["A3_game_adaptive"]:
            fold_metrics["A3_game_adaptive"][k].append(m[k])

        print(f"    STATIC={fold_metrics['STATIC']['auc'][-1]:.4f}  "
              f"A1={fold_metrics['A1_online']['auc'][-1]:.4f}  "
              f"A2={fold_metrics['A2_bayesian']['auc'][-1]:.4f}  "
              f"A3={fold_metrics['A3_game_adaptive']['auc'][-1]:.4f}")

    summary = {"band": band_name, "threshold_cp": BLUNDER_THRESHOLD_CP, "n_rows": len(df_band),
               "n_players": int(df_band["mover_username"].nunique()),
               "blunder_rate": float(y_all.mean())}
    for method, m in fold_metrics.items():
        summary[method] = {
            "auc_mean": float(np.mean(m["auc"])), "auc_std": float(np.std(m["auc"])),
            "ap_mean": float(np.mean(m["ap"])), "logloss_mean": float(np.mean(m["logloss"])),
        }

    avg_beta_static = {}
    for name in BASE_MODEL_NAMES:
        avg_beta_static[name] = {
            regime: float(np.mean([bt[name][regime] for bt in beta_tables_static]))
            for regime in REGIMES
        }
    summary["beta_static_avg"] = avg_beta_static

    avg_beta_a2 = {}
    for name in BASE_MODEL_NAMES:
        avg_beta_a2[name] = {}
        for regime in REGIMES:
            betas = [bt[name][regime]["beta"] for bt in beta_tables_a2]
            stds = [bt[name][regime]["std"] for bt in beta_tables_a2]
            avg_beta_a2[name][regime] = {"beta": float(np.mean(betas)), "std_laplace": float(np.mean(stds))}
    summary["beta_a2_bayesian_avg"] = avg_beta_a2

    overall_vote_auc = roc_auc_score(y_all, oof_vote)
    overall_static_auc = roc_auc_score(y_all, oof_static)
    overall_a3_auc = roc_auc_score(y_all, oof_a3)
    summary["disagreement_overall"] = {
        "vote_auc": float(overall_vote_auc), "static_auc": float(overall_static_auc),
        "a3_auc": float(overall_a3_auc),
    }

    buckets = pd.qcut(oof_disagreement, q=N_DISAGREEMENT_BUCKETS, duplicates="drop")
    df_result = pd.DataFrame({
        "bucket": buckets, "disagreement": oof_disagreement,
        "y": y_all, "vote": oof_vote, "static": oof_static, "a3": oof_a3,
    })
    bucket_table = []
    for bucket_label, group in df_result.groupby("bucket", observed=True):
        vote_auc = roc_auc_score(group["y"], group["vote"])
        static_auc = roc_auc_score(group["y"], group["static"])
        a3_auc = roc_auc_score(group["y"], group["a3"])
        bucket_table.append({
            "bucket_range": str(bucket_label), "n": int(len(group)),
            "blunder_rate": float(group["y"].mean()),
            "vote_auc": float(vote_auc), "static_auc": float(static_auc),
            "static_gain": float(static_auc - vote_auc),
            "a3_auc": float(a3_auc), "a3_gain": float(a3_auc - vote_auc),
        })
    summary["disagreement_buckets"] = bucket_table

    median_disagreement = float(np.median(oof_disagreement))
    top10_threshold = float(np.quantile(oof_disagreement, 0.9))
    low_mask = oof_disagreement <= median_disagreement
    high_mask = oof_disagreement >= top10_threshold
    extremes = {}
    for label, mask in [("bottom50", low_mask), ("top10", high_mask)]:
        vote_auc = roc_auc_score(y_all[mask], oof_vote[mask])
        static_auc = roc_auc_score(y_all[mask], oof_static[mask])
        a3_auc = roc_auc_score(y_all[mask], oof_a3[mask])
        extremes[label] = {
            "n": int(mask.sum()), "vote_auc": float(vote_auc),
            "static_auc": float(static_auc), "static_gain": float(static_auc - vote_auc),
            "a3_auc": float(a3_auc), "a3_gain": float(a3_auc - vote_auc),
        }
    summary["disagreement_extremes"] = extremes

    with open(result_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Saved to {result_path}")

    plot_beta_shift(avg_beta_static, band_name, f"{FIGURES_DIR}/{safe_name}_beta_shift_300cp.png")
    plot_disagreement_gains(bucket_table, band_name, f"{FIGURES_DIR}/{safe_name}_disagreement_300cp.png")
    print(f"  Figures saved to {FIGURES_DIR}/")


def main():
    print("Loading dataset...")
    df_all = pd.read_parquet(IN_PATH)
    print(f"  {len(df_all):,} rows")

    for band in BANDS:
        try:
            run_band(band, df_all)
        except Exception as e:
            print(f"\n!!! ERROR in band {band}: {e!r}")
            print("Continuing to next band.")
            continue

    print(f"\n\n{'='*70}\nFINAL SUMMARY — 300cp threshold\n{'='*70}")
    for band in BANDS:
        safe_name = band.replace("+", "plus")
        path = f"{RESULTS_DIR}/{safe_name}_final_results_300cp.json"
        if not os.path.exists(path):
            print(f"\n{band}: NOT COMPLETED")
            continue
        with open(path) as f:
            s = json.load(f)
        print(f"\n--- {band} ---  n={s['n_rows']:,}  players={s['n_players']:,}  "
              f"blunder_rate={100*s['blunder_rate']:.2f}%")
        print(f"  STATIC AUC={s['STATIC']['auc_mean']:.4f}  "
              f"A1={s['A1_online']['auc_mean']:.4f}  "
              f"A2={s['A2_bayesian']['auc_mean']:.4f}  "
              f"A3={s['A3_game_adaptive']['auc_mean']:.4f}")
        print(f"  HGB beta <5s->:30s: "
              f"{s['beta_static_avg']['HGB']['<5s']:.3f} -> {s['beta_static_avg']['HGB']['>30s']:.3f}")
        buckets = s["disagreement_buckets"]
        print(f"  Disagreement gain (STATIC) lowest->highest bucket: "
              f"{buckets[0]['static_gain']:+.4f} -> {buckets[-1]['static_gain']:+.4f}")
        print(f"  Disagreement gain (A3) lowest->highest bucket: "
              f"{buckets[0]['a3_gain']:+.4f} -> {buckets[-1]['a3_gain']:+.4f}")

    print(f"\nAll JSON results in: {RESULTS_DIR}")
    print(f"All figures in: {FIGURES_DIR}")

    print(f"\n\n{'='*70}\n150cp vs 300cp — QUICK COMPARISON\n{'='*70}")
    old_results_dir = f"{FEATURES_DIR}/ablation_results_final"
    for band in BANDS:
        safe_name = band.replace("+", "plus")
        p300 = f"{RESULTS_DIR}/{safe_name}_final_results_300cp.json"
        p150 = f"{old_results_dir}/{safe_name}_final_results.json"
        if os.path.exists(p300) and os.path.exists(p150):
            with open(p300) as f:
                s300 = json.load(f)
            with open(p150) as f:
                s150 = json.load(f)
            print(f"{band:12s}  150cp STATIC={s150['STATIC']['auc_mean']:.4f}  "
                  f"300cp STATIC={s300['STATIC']['auc_mean']:.4f}  "
                  f"(diff {s300['STATIC']['auc_mean']-s150['STATIC']['auc_mean']:+.4f})")


if __name__ == "__main__":
    main()