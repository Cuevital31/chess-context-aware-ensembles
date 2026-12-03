# Paper results → code → output

Runs are named `<band>__<label>__<features>__<split>` (band `2700plus` = 2700+); each run
writes `results/runs/<name>.json` (summary) and `<name>__oof.parquet` (pooled out-of-fold
predictions; not distributed because it contains usernames).
All analysis outputs are in `results/analysis/`.

| Paper element | Content | Runs (`src/dbws_cv.py` via `src/run_all.py`) | Analysis script | Output |
|---|---|---|---|---|
| Table 1 (`tab:dataset`) and §3.1 time-control share | games, plies, movers, blunder rates | – | `dataset_stats.py` | `dataset_stats.json`, `tables/dataset.tex` |
| Table 2 (`tab:main`) | AUC ladder, cp300, paper features | `*__y_cp300__paper__player_purged` (3 bands) | `dbws_analyze.py` | `tables/main_y_cp300_paper.tex`, `RESULTS_SUMMARY.md` |
| Table 3 (`tab:contrasts`) | paired ΔAUC with CIs, fold counts | same as Table 2 | `dbws_analyze.py` | `RESULTS_SUMMARY.md` (contrast block of each run; ×10⁻³ in the paper) |
| §6.1 calibration (ECE, Brier) | ECE per meta-model | same as Table 2 | `dbws_analyze.py` | `RESULTS_SUMMARY.md` |
| Figure 1 (`fig:disagreement`) | ΔAUC by disagreement quintile | same as Table 2 | `dbws_analyze.py` | `figures/disagreement_y_cp300_paper.pdf`; numbers and game-length analysis in `RESULTS_SUMMARY.md` |
| Figure 2 (`fig:beta`) | DBWS effective weights vs clock time | same as Table 2 | `dbws_analyze.py` | `figures/beta_curves_y_cp300.pdf`; beta shift, logit correlations, condition number in `RESULTS_SUMMARY.md` |
| Table 4 (`tab:blindhist`) | blind and history feature sets | `*__y_cp300__blind__player_purged`, `*__y_cp300__hist__player_purged` | `dbws_analyze.py` | `tables/main_y_cp300_blind.tex`, `tables/main_y_cp300_hist.tex`, `RESULTS_SUMMARY.md` |
| Table 5 (`tab:wp`) and §6.3 WP results | win-probability label | `*__y_wp__paper__…`, `*__y_wp__hist__…`, `*__y_wp__full__…` | `dbws_analyze.py` | `tables/main_y_wp_paper.tex`, `main_y_wp_hist.tex`, `main_y_wp_full.tex` |
| Table 6 (`tab:criticality`) | plies with g < 300 | cp300 paper purged runs | `criticality_check.py --B 300` | `criticality.json`, `tables/criticality.tex` |
| Table 7 (`tab:leakage`) | evaluation-protocol ladder | `1700-2200__y_cp300__paper__{game,player,player_purged}` | `dbws_analyze.py` | `RESULTS_SUMMARY.md` |
| Appendix A | A1/A2 variants (preliminary) | – | `appendix_a/a1_a2_preliminary.py` | `results/appendix_a/a1_a2_preliminary_output.txt` |
| Appendix B (`tab:robustboot`) | game-level / two-way bootstrap | cp300 paper purged runs | `robust_bootstrap.py --B 500` | `robust_bootstrap.json`, `tables/robust_bootstrap.tex` |
| Appendix C | inner folds purged | `*__y_cp300__paper__player_purged_inner` (`dbws_cv.py --split player_purged_inner --n-inner 3`) | `inner_purge_compare.py` | `inner_purge.json` |

Table numbers refer to the order of tables in the submitted manuscript; the LaTeX labels are
given in parentheses.
