#!/usr/bin/env bash
# All experiments and analyses of the paper on the de-duplicated master dataset.
# The three band queues are independent and run in parallel.
set -euo pipefail
cd "$(dirname "$0")/../src"
export CCE_FEATURES_DIR="${CCE_FEATURES_DIR:-$(cd .. && pwd)/data/features_dedup}"
python dbws_common.py                                   # per-band caches
for b in 1700-2200 2201-2700 2700+; do
  ( python run_all.py --band "$b"
    python dbws_cv.py --band "$b" --split player_purged_inner --n-inner 3 ) &
done
wait
python dbws_analyze.py --B 500
python criticality_check.py --B 300
python robust_bootstrap.py --B 500
python inner_purge_compare.py
python dataset_stats.py
