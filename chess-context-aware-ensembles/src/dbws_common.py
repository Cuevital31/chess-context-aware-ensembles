"""
dbws_common.py — shared data preparation for the DBWS journal-revision experiments.

Builds a compact per-band cache (parquet) from master_dataset_with_folds.parquet
with:
  * three alternative blunder labels
      - y_cp300 : cp_loss >= 300 (paper's current definition)
      - y_cp150 : cp_loss >= 150
      - y_wp    : drop in mover's winning chances >= 0.30 (Lichess-style
                  "blunder" judgement; cp clipped to +-1000 so that
                  already-decided positions are not labelled as blunders)
  * the paper's 13 model-input features ("paper" feature set)
  * engine-state features (eval of the position BEFORE the move — pre-move,
    therefore causal / leakage-free)
  * causal in-game history features (computed only from moves played
    earlier in the same game; available to a real-time system after the
    engine has evaluated previous moves — exactly the information A3 uses)

Everything here is deterministic and only depends on the parquet file.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)  # [repo] repository root
# [repo] paths are configurable via environment variables (defaults: inside the repository)
FEATURES_DIR = os.environ.get("CCE_FEATURES_DIR", os.path.join(REPO, "data", "features"))
MASTER = os.path.join(FEATURES_DIR, "master_dataset_with_folds.parquet")
CACHE_DIR = os.environ.get("CCE_CACHE_DIR", os.path.join(REPO, "data", "cache"))
RESULTS_DIR = os.environ.get("CCE_RESULTS_DIR", os.path.join(REPO, "results", "runs"))
ANALYSIS_DIR = os.environ.get("CCE_ANALYSIS_DIR", os.path.join(REPO, "results", "analysis"))

BANDS = ["1700-2200", "2201-2700", "2700+"]
MIN_PLY = 20  # same evaluation filter as the paper's final runs

# ---------------------------------------------------------------- features
PAPER_FEATURES = [
    "material_diff_mover_norm", "mobility_diff_mover", "king_danger_mover",
    "passed_pawns_diff_mover", "doubled_pawns_diff_mover", "move_number",
    "avg_elo", "mover_is_white",
    "log_t", "low_time_flag_5s", "low_time_flag_10s", "log_gap", "log_t_x_log_gap",
]
CONTEXT_FEATURES = ["log_t", "low_time_flag_5s", "low_time_flag_10s", "log_gap", "log_t_x_log_gap"]
EVAL_FEATURES = ["eval_mover", "abs_eval", "mate_flag"]
HIST_FEATURES = [
    "h_own_prev_loss", "h_own_mean_loss", "h_own_n_err", "h_opp_prev_loss",
    "h_own_prev_time_used", "h_clock_ratio",
]
FEATURE_SETS = {
    "paper": PAPER_FEATURES,
    "blind": [f for f in PAPER_FEATURES if f not in CONTEXT_FEATURES],
    "eval": PAPER_FEATURES + EVAL_FEATURES,
    "hist": PAPER_FEATURES + HIST_FEATURES,
    "full": PAPER_FEATURES + EVAL_FEATURES + HIST_FEATURES,
}
LABELS = ["y_cp300", "y_cp150", "y_wp"]

KEEP_COLS = [
    "band", "game_id", "ply", "mover_color", "mover_username", "opponent_username",
    "mover_elo", "opponent_elo", "cp_before", "cp_after", "cp_loss",
    "clock_before_move_s", "clock_after_move_s", "time_used_s", "move_number",
    "gap_clipped", "log_t", "low_time_flag_5s", "low_time_flag_10s", "log_gap",
    "log_t_x_log_gap", "material_diff_mover_norm", "mobility_diff_mover",
    "king_danger_mover", "passed_pawns_diff_mover", "doubled_pawns_diff_mover",
    "base_time_s", "increment_s", "time_control",
]


def winning_chances(cp):
    """Lichess winning-chances transform, range [-1, 1]; cp clipped to +-1000."""
    cp = np.clip(cp, -1000, 1000)
    return 2.0 / (1.0 + np.exp(-0.00368208 * cp)) - 1.0


def _add_labels(df: pd.DataFrame) -> pd.DataFrame:
    df["y_cp300"] = (df["cp_loss"] >= 300).astype(np.int8)
    df["y_cp150"] = (df["cp_loss"] >= 150).astype(np.int8)
    wc_drop = (winning_chances(df["cp_before"].values) - winning_chances(df["cp_after"].values)) / 2.0
    # /2 -> expected-score scale [0,1]; Lichess "blunder" = winning-chances drop >= 0.3
    # on the [-1,1] scale, i.e. >= 0.15 expected score.
    df["wp_drop"] = wc_drop.astype(np.float32)
    df["y_wp"] = (wc_drop * 2.0 >= 0.30).astype(np.int8)
    return df


def _add_eval(df: pd.DataFrame) -> pd.DataFrame:
    cpb = df["cp_before"].values.astype(float)
    df["eval_mover"] = np.clip(cpb, -1000, 1000) / 100.0
    df["abs_eval"] = np.abs(df["eval_mover"])
    df["mate_flag"] = (np.abs(cpb) >= 5000).astype(np.int8)
    return df


def _add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Causal in-game history. df must be sorted by (game_id, ply)."""
    loss = np.clip(df["cp_loss"].values.astype(float), 0, 1000) / 100.0
    df["_loss"] = loss
    # "error" for history counting: winning-chances based (label-agnostic, so
    # that the history features are identical whichever target is used)
    df["_err"] = (df["wp_drop"].values * 2.0 >= 0.30).astype(float)
    g_own = df.groupby(["game_id", "mover_color"], sort=False)
    df["h_own_prev_loss"] = g_own["_loss"].shift(1).fillna(0.0)
    cum_loss = g_own["_loss"].cumsum() - df["_loss"]
    n_prev = g_own.cumcount()
    df["h_own_mean_loss"] = np.where(n_prev > 0, cum_loss / n_prev.clip(lower=1), 0.0)
    df["h_own_n_err"] = g_own["_err"].cumsum() - df["_err"]
    df["h_own_prev_time_used"] = np.log1p(g_own["time_used_s"].shift(1).fillna(0.0).clip(lower=0))
    g_game = df.groupby("game_id", sort=False)
    df["h_opp_prev_loss"] = g_game["_loss"].shift(1).fillna(0.0)
    opp_clock = g_game["clock_after_move_s"].shift(1)
    own_clock = df["clock_before_move_s"]
    df["h_clock_ratio"] = np.log((own_clock + 1.0) / (opp_clock.fillna(own_clock) + 1.0))
    df.drop(columns=["_loss", "_err"], inplace=True)
    return df


def build_cache(force: bool = False) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    paths = {b: cache_path(b) for b in BANDS}
    if not force and all(os.path.exists(p) for p in paths.values()):
        return
    print("[cache] reading master parquet ...", flush=True)
    df = pd.read_parquet(MASTER, columns=KEEP_COLS)
    df.sort_values(["game_id", "ply"], inplace=True, kind="mergesort")
    df.reset_index(drop=True, inplace=True)
    df["avg_elo"] = (df["mover_elo"] + df["opponent_elo"]) / 2.0
    df["mover_is_white"] = (df["mover_color"] == "white").astype(np.int8)
    df = _add_labels(df)
    df = _add_eval(df)
    df = _add_history(df)
    # game length (in plies) — needed for the A3-vs-game-length analysis
    df["game_len"] = df.groupby("game_id")["ply"].transform("max") + 1
    df = df[df["ply"] >= MIN_PLY].reset_index(drop=True)
    for b in BANDS:
        sub = df[df["band"] == b].reset_index(drop=True)
        sub.to_parquet(paths[b], index=False)
        print(f"[cache] {b}: {len(sub):,} rows -> {paths[b]}", flush=True)


def cache_path(band: str) -> str:
    return os.path.join(CACHE_DIR, f"{band.replace('+', 'plus')}.parquet")


def load_band(band: str, sample_players: float | None = None, seed: int = 0) -> pd.DataFrame:
    build_cache()
    df = pd.read_parquet(cache_path(band))
    if sample_players and sample_players < 1.0:
        players = df["mover_username"].unique()
        rng = np.random.RandomState(seed)
        keep = set(rng.choice(players, size=int(len(players) * sample_players), replace=False))
        df = df[df["mover_username"].isin(keep)].reset_index(drop=True)
    return df


if __name__ == "__main__":
    build_cache(force=True)
