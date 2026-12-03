#!/usr/bin/env bash
# Data pipeline in the order used for the paper (see REPRODUCIBILITY.md).
# Steps 02 and 05 run Stockfish and take days of CPU time; they can be resumed.
set -euo pipefail
cd "$(dirname "$0")/.."
python pipeline/01a_sample_lower_bands_run1.py
python pipeline/01b_sample_lower_bands_run2.py
python pipeline/01c_sample_2700plus_dumpscan.py
python pipeline/02_engine_features.py
python pipeline/03_merge_bands.py
python pipeline/04_time_features.py
python pipeline/05_multipv_gap.py
python pipeline/06_merge_gap.py
python pipeline/07_board_features.py
python pipeline/08_merge_board_features.py
python pipeline/09_player_folds.py
python pipeline/10_remove_repeated_games.py
