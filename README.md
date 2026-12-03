# Where Should Context Go? Context-aware ensembles for human blunder prediction

Code accompanying the article

> A. Cüvitoğlu. *Where Should Context Go? Context-Aware Ensemble Weighting for Human Blunder
> Prediction in Blitz Chess at Scale.* (under review)

The study asks where contextual information (remaining clock time, positional criticality,
in-game history) should enter a predictive model of human blunders in Lichess blitz games:
as base-learner features, as meta-level ensemble weights (Dynamic Beta-Weighted Stacking,
DBWS) or as within-game adaptation (game-adaptive DBWS, A3). All methods are compared on a
purged player-level cross-validation with player-cluster bootstrap inference.

Every script in this repository is the code that produced the paper's results; only path
configuration lines were edited for portability (see [`docs/CODE_PROVENANCE.md`](docs/CODE_PROVENANCE.md)
for the full diff against the original sources).

## Repository layout

```
pipeline/      data collection and feature extraction (Lichess archives -> Stockfish -> features)
src/           experiments (cross-validation, all methods) and statistical analysis
appendix_a/    preliminary A1/A2 variant study (Appendix A of the paper)
tests/         synthetic-data generator and end-to-end smoke test
results/       summary results of every run used in the paper, LaTeX tables, figures
data/          game manifest (Lichess URLs of all sampled games); raw data are not redistributed
docs/          code provenance, table/figure-to-script map
scripts/       convenience runners for the pipeline and the experiments
```

## Installation

```bash
conda env create -f environment.yml      # or: pip install -r requirements.txt  (Python 3.10+)
conda activate cce
```

Stockfish is only needed for re-running the data pipeline (`pipeline/02`, `pipeline/05`).
The paper used **Stockfish 14.1** (Ubuntu 22.04 package `stockfish 14.1-1`), depth 12 with a
3-second cap per position, MultiPV = 2 for the criticality gap. Set `STOCKFISH_PATH` if the
binary is not at `/usr/games/stockfish`.

## Quick check (no data needed)

```bash
python tests/smoke_test.py
```

runs every experiment and analysis script end-to-end on a small synthetic dataset
(about 5-15 minutes on a laptop). The synthetic data have no meaning; the test only checks that
the code path runs and writes all outputs.

## Reproducing the paper

All paths are configurable through environment variables (defaults are inside the repository):

| variable | default | content |
|---|---|---|
| `CCE_RAW_DIR` | `data/raw_games` | sampled PGN files |
| `CCE_FEATURES_DIR` | `data/features` | per-move feature tables, master dataset |
| `CCE_DEDUP_DIR` | `data/features_dedup` | master dataset without repeated game records |
| `CCE_CACHE_DIR` | `data/cache` | per-band experiment caches |
| `CCE_RESULTS_DIR` | `results/runs` | per-run JSON summaries and out-of-fold predictions |
| `CCE_ANALYSIS_DIR` | `results/analysis` | bootstrap statistics, LaTeX tables, figures |
| `STOCKFISH_PATH` | `/usr/games/stockfish` | engine binary |

1. **Data pipeline** (`scripts/run_pipeline.sh`; steps and their order are described in
   [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)). Stockfish analysis is the expensive part
   (several days of CPU time on an 8-core machine).
2. **Experiments** (`scripts/run_experiments.sh`) — point `CCE_FEATURES_DIR` to the
   de-duplicated master dataset (`data/features_dedup`). 23 cross-validation runs, about 20-60
   minutes each on a 24-thread workstation; the three rating bands can run in parallel.
3. **Analysis** — `src/dbws_analyze.py`, `src/criticality_check.py`, `src/robust_bootstrap.py`,
   `src/inner_purge_compare.py`, `src/dataset_stats.py`.

[`docs/RESULTS_MAP.md`](docs/RESULTS_MAP.md) lists, for every table, figure and appendix of the
paper, the script and the output file that produce it.

## Data

The games come from the [Lichess Open Database](https://database.lichess.org) (CC0).
The raw PGN files and the per-move feature tables are not redistributed here because they
contain player usernames. `data/game_manifest.csv.gz` lists the Lichess URL of every sampled
game, so the exact sample can be re-downloaded without re-running the sampling scripts. The manifest contains no usernames, but each URL leads to a public Lichess game page that shows the players' public profiles, so the manifest should not be regarded as fully anonymised data.

## Licence

Code: see [`LICENSE`](LICENSE). Lichess data: CC0.

## Citation

See [`CITATION.cff`](CITATION.cff).
