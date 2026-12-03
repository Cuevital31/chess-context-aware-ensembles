"""
make_synthetic_master.py — writes a SMALL SYNTHETIC master_dataset_with_folds.parquet
with the exact column schema that src/dbws_common.py reads, so that the whole
experiment and analysis code path can be exercised without the real data.

The numbers are random (with a weak, built-in time-pressure effect so that every
model has signal); they carry no meaning and are NOT used anywhere in the paper.

  python tests/make_synthetic_master.py --out <dir> [--games-per-band 300]
"""
import argparse
import os

import numpy as np
import pandas as pd

BANDS = {"1700-2200": 1950, "2201-2700": 2450, "2700+": 2800}


def make(out_dir, games_per_band=300, n_players=60, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for band, elo0 in BANDS.items():
        players = [f"synthetic_{band}_{i}" for i in range(n_players)]
        for gi in range(1, games_per_band + 1):
            w, b = rng.choice(players, 2, replace=False)
            n_ply = int(rng.randint(40, 90))
            clock = {"white": 180.0, "black": 180.0}
            cp = 0.0
            for ply in range(n_ply):
                color = "white" if ply % 2 == 0 else "black"
                mover, opp = (w, b) if color == "white" else (b, w)
                t_before = clock[color]
                used = float(min(t_before - 0.1, rng.exponential(3.0))) if t_before > 0.2 else 0.05
                clock[color] = max(0.1, t_before - used)
                gap = float(np.clip(rng.exponential(60.0), 0, 1000))
                pressure = 1.0 / (1.0 + t_before / 10.0)
                p_err = 0.03 + 0.25 * pressure + 0.0002 * min(gap, 300)
                loss = float(rng.exponential(400.0)) if rng.rand() < p_err else float(rng.exponential(20.0))
                cp_before = cp if color == "white" else -cp
                cp_after = cp_before - loss
                cp = cp_after if color == "white" else -cp_after
                cp = float(np.clip(cp, -3000, 3000))
                rows.append({
                    "band": band, "game_id": f"{band}__{gi}", "ply": ply, "mover_color": color,
                    "mover_username": mover, "opponent_username": opp,
                    "mover_elo": elo0 + rng.randint(-150, 150), "opponent_elo": elo0 + rng.randint(-150, 150),
                    "cp_before": cp_before, "cp_after": cp_after, "cp_loss": max(loss, 0.0),
                    "clock_before_move_s": t_before, "clock_after_move_s": clock[color], "time_used_s": used,
                    "move_number": ply // 2 + 1, "gap_clipped": gap,
                    "log_t": np.log(t_before + 1), "low_time_flag_5s": int(t_before < 5),
                    "low_time_flag_10s": int(t_before < 10), "log_gap": np.log1p(gap),
                    "log_t_x_log_gap": np.log(t_before + 1) * np.log1p(gap),
                    "material_diff_mover_norm": rng.normal(0, 0.1), "mobility_diff_mover": rng.normal(0, 5),
                    "king_danger_mover": rng.poisson(1.0), "passed_pawns_diff_mover": rng.randint(-2, 3),
                    "doubled_pawns_diff_mover": rng.randint(-2, 3),
                    "base_time_s": 180, "increment_s": 0, "time_control": "180+0",
                })
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "master_dataset_with_folds.parquet")
    df.to_parquet(path, index=False)
    print(f"synthetic master: {len(df):,} rows -> {path}")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--games-per-band", type=int, default=300)
    a = ap.parse_args()
    make(a.out, a.games_per_band)
