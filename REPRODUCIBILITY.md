# Reproducibility notes

This document describes exactly how the data were collected and processed and how the
experiments were run. Where the original work deviated from a clean, single-pass procedure,
this is stated explicitly.

## 1. Data collection (`pipeline/01*`)

Source: monthly *standard rated* archives of the Lichess Open Database
(`lichess_db_standard_rated_YYYY-MM.pgn.zst`). Common filters in all sampling scripts:
event name contains "Blitz", at least 20 plies, band membership by the average rating of the
two players, a per-player cap on the number of games (counted for both players), archives
streamed in the order listed in each script. Clock annotations (`%clk`) are not a sampling
filter, but every sampled move had one (step 03 reports 0 missing clock values).

| band | script(s) | archives scanned | per-player cap | games in file |
|---|---|---|---|---|
| 1700–2200 | `01a` (target 8,000), then `01b` (target 20,000) | 2026-06 (2026-05 listed but not needed) | 8 | 28,000 records, 20,000 unique |
| 2201–2700 | `01a`, then `01b` | 2026-06 | 10 | 28,000 records, 20,000 unique |
| 2700+ | `01c` | 2026-06, 05, 04, 03, 02, 01 | 30 | 18,237 |

**Repeated records.** `01a` and `01b` both scan the June-2026 archive from its start and
append to the same output file. Because the selection is deterministic, the first 8,000 games
written by `01b` are the same games written by `01a`; games 8,001–16,000 of the two lower-band
files therefore repeat games 1–8,000 (identical Lichess URL). The pipeline steps 02–09 were run
on the files as produced. **Step `pipeline/10_remove_repeated_games.py` removes the repeated
records (keeping the first occurrence) before the experiments**; all results in the paper and
in `results/` are computed on the de-duplicated data (58,237 unique games). The 2700+ file
contains no repeated records, and its experiment cache is identical with and without step 10.

`data/game_manifest.csv.gz` lists every record (`band`, `game_id`, Lichess URL, and the
`game_id` of the first occurrence for repeated records).

The 2700+ band could not be filled from a single month (about a hundred distinct players
above 2700 per month), so six monthly archives were scanned. The sampling script was
interrupted and resumed several times during collection; the file used is the one produced by
`01c` as listed above.

## 2. Feature extraction (`pipeline/02`–`09`, originally run on Google Colab, 8 vCPUs)

| step | script | output | notes |
|---|---|---|---|
| 02 | `02_engine_features.py` | `<band>_features.csv` | Stockfish 14.1, depth 12, 3 s cap; centipawn loss, clocks; at most 120 plies per game; resumable |
| 03 | `03_merge_bands.py` | `master_dataset.parquet` | |
| 04 | `04_time_features.py` | `master_dataset_with_time_features.parquet` | log-time, low-time flags |
| 05 | `05_multipv_gap.py` | `<band>_gap.csv` | MultiPV = 2 gap between best and second-best move, depth 12, 3 s cap |
| 06 | `06_merge_gap.py` | `master_dataset_v2.parquet` | gap clipped to [0, 1000] |
| 07 | `07_board_features.py` | `<band>_chess_features.csv` | python-chess board features (no engine) |
| 08 | `08_merge_board_features.py` | `master_dataset_final.parquet` | |
| 09 | `09_player_folds.py` | `master_dataset_with_folds.parquet` | adds a `fold` column (not used by `src/`, which builds its own folds) |
| 10 | `10_remove_repeated_games.py` | `features_dedup/master_dataset_with_folds.parquet` | see §1 |

Steps 02 and 05 write CSV batches and skip games already present, so a crashed run can be
resumed; they were run in several sessions. Observed throughput on Colab: about 1 game/s
(step 02) and 0.5 game/s (step 05).

`python-chess` was installed from PyPI in Colab without pinning (July–August 2026); its exact
version was not recorded. Any version ≥ 1.10 provides the API used.

## 3. Experiments (`src/`)

* `dbws_common.py` builds per-band caches from the master dataset: labels (cp300, cp150,
  win-probability), pre-move evaluation features, causal in-game history features; plies 0–19
  are excluded from evaluation but used for history features.
* `dbws_cv.py` runs one configuration (band × label × feature set × split) and stores pooled
  out-of-fold predictions (`*__oof.parquet`) and a JSON summary.
* Splits: `player_purged` (main): 5-fold `GroupKFold` on the mover, training rows of every
  game with rows in the test fold removed; `player`; `game`; `player_purged_inner`
  (Appendix C: inner folds purged as well).
* Base learners: LR, RF (200 trees, depth 8), HGB (lr 0.05, depth 5, 200 iterations),
  MLP (64-32, early stopping), all with `random_state=42`. Out-of-fold base predictions for
  the meta-learners come from a 3-fold inner player-level `GroupKFold` (the paper states this).
* A3 hyper-parameters: grid η ∈ {0.005, 0.01, 0.02, 0.05, 0.1} × λ ∈ {0.90, 0.95, 0.98, 1.0},
  selected per outer fold on a 2-fold player split of the outer training data; warm-up 10 plies.
* `GroupKFold` is deterministic (no shuffling); all bootstrap analyses use fixed seeds.
* `run_all.py` runs the experiment matrix of one band (E1–E6; E6 only for 1700–2200).

Runtime on the machine used for the paper (Intel i7-14650HX, 24 threads, 32 GB RAM, Windows 11,
Python 3.13, scikit-learn 1.6.1): 25–55 minutes per run; three band queues in parallel finish
in about 7 hours. Peak memory per process is a few GB.

## 4. Statistical analysis

| script | content |
|---|---|
| `dbws_analyze.py --B 500` | pooled AUC, player-cluster Poisson bootstrap CIs, paired contrasts, ECE/Brier, disagreement and game-length analyses, beta curves, collinearity diagnostics, LaTeX tables, figures, `RESULTS_SUMMARY.md` |
| `criticality_check.py --B 300` | re-evaluation on plies with criticality gap g < 300 cp |
| `robust_bootstrap.py --B 500` | game-level and two-way product-weight bootstrap (Appendix B) |
| `inner_purge_compare.py` | main vs inner-purged runs (Appendix C) |
| `dataset_stats.py` | data table and time-control shares |

## 5. Appendix A (A1/A2 variants)

`appendix_a/a1_a2_preliminary.py` is the preliminary study reported in Appendix A
(output: `results/appendix_a/a1_a2_preliminary_output.txt`). It is a separate, earlier
script (5 inner folds, player-level `GroupKFold` without purging). The reported numbers come
from a run on the de-duplicated dataset produced by step 10 (4,547,640 plies):

```bash
CCE_FEATURES_DIR=data/features_dedup python appendix_a/a1_a2_preliminary.py
```

It writes one JSON per band to `data/features_dedup/ablation_results_final_300cp/` and skips bands
whose JSON already exists. It is reported in the paper only as a preliminary comparison of
A1/A2 against static DBWS within the same run.

## 6. What is not included

* Raw PGN files, per-move feature tables, experiment caches and out-of-fold prediction files:
  they contain Lichess usernames (available from the author on request).
* Exploratory notebook cells that did not produce data or results used in the paper.
