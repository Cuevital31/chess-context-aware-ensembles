"""
STAGE 4 — Positional ambiguity gap (g) via Stockfish multiPV=2.

g = |eval(best move) - eval(second-best move)|, computed on the position
BEFORE the mover's move (this is the decision-point ambiguity, matching
the published definition: "en iyi ile ikinci en iyi hamle arasındaki
centipawn farkı").

This is a SEPARATE scan from Stage 3 — cp_before/cp_after used single-PV
search and can't be reused for gap. Output is later merged into the
master dataset on (band, game_id, ply).

All crash-safety lessons from Stage 3 applied from the start:
  - persistent per-worker Stockfish instance (no per-game restart cost)
  - per-game timeout (90s) + pool-restart-on-hang (never permanently stuck)
  - incremental CSV writes, flushed+fsync'd every batch
  - fast pandas-based resume check + fast text-scan game count
  - depth+time combined Stockfish limit (no runaway searches)

Setup in Colab:
    !apt-get install -y stockfish -q
    !pip install python-chess pandas -q
"""

import os
import csv
import re
import io
import chess
import chess.pgn
import chess.engine
import multiprocessing as mp
from datetime import datetime

DATA_DIR = os.environ.get("CCE_RAW_DIR", "data/raw_games")  # [repo] was Colab Drive path
OUTPUT_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path

FILES = {
    "1700-2200": f"{DATA_DIR}/band_1700_2200.pgn",
    "2201-2700": f"{DATA_DIR}/band_2201_2700.pgn",
    "2700+":     f"{DATA_DIR}/band_2700_plus_DUMPSCAN.pgn",
}

STOCKFISH_PATH = os.environ.get("STOCKFISH_PATH", "/usr/games/stockfish")  # [repo] configurable
ANALYSIS_DEPTH = 12             # matches Stage 3 for methodological consistency
ANALYSIS_TIME_CAP_S = 3.0       # safety cap, same rationale as Stage 3
MAX_PLY_PER_GAME = 120          # matches Stage 3
BATCH_SIZE = 100
NUM_WORKERS = max(1, (os.cpu_count() or 2) - 1)
PER_GAME_TIMEOUT_S = 90

# Set to a small number (e.g. 300) for a quick test run on just the first N
# games of each band before committing to the full multi-hour scan. Set to
# None for the real full run.
LIMIT_GAMES_FOR_TEST = None

FIELDNAMES = ["band", "game_id", "ply", "pv1_cp", "pv2_cp", "gap_cp"]


def cp_from_score(score):
    """Signed centipawn from White's perspective; mate scores clipped."""
    white_score = score.white()
    if white_score.is_mate():
        mate_in = white_score.mate()
        return 10000 if mate_in > 0 else -10000
    return white_score.score()


def count_games_fast(path):
    n = 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("[Event"):
                n += 1
    return n


def load_processed_game_ids(csv_path):
    if not os.path.exists(csv_path):
        return set()
    import pandas as pd
    try:
        ids = pd.read_csv(csv_path, usecols=["game_id"])["game_id"]
        return set(ids.unique())
    except Exception as e:
        print(f"  WARNING: fast resume-check failed ({e}), starting from empty set.")
        return set()


def iter_games(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        idx = 0
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            idx += 1
            yield idx, game


import threading
import atexit

_worker_engine = None


def _init_worker():
    global _worker_engine
    _worker_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    atexit.register(lambda: _worker_engine.quit())


def process_one_game(args):
    """Runs in a worker process. One multiPV=2 search per move (the
    pre-move position), reusing the worker's persistent Stockfish instance."""
    global _worker_engine
    band_name, game_idx, game_pgn_str = args
    game = chess.pgn.read_game(io.StringIO(game_pgn_str))
    if game is None:
        return []

    game_id = f"{band_name}__{game_idx}"
    rows = []
    engine = _worker_engine
    board = game.board()
    limit = chess.engine.Limit(depth=ANALYSIS_DEPTH, time=ANALYSIS_TIME_CAP_S)

    for ply, move in enumerate(game.mainline_moves()):
        if ply >= MAX_PLY_PER_GAME:
            break

        info = engine.analyse(board, limit, multipv=2)
        # info is a list of dicts (one per requested PV) when multipv>1
        if isinstance(info, list) and len(info) >= 2:
            pv1_cp = cp_from_score(info[0]["score"])
            pv2_cp = cp_from_score(info[1]["score"])
        elif isinstance(info, list) and len(info) == 1:
            # only one legal move available (e.g. forced move) — no second PV exists
            pv1_cp = cp_from_score(info[0]["score"])
            pv2_cp = pv1_cp  # gap = 0, position was not ambiguous, it was forced
        else:
            pv1_cp = cp_from_score(info["score"])
            pv2_cp = pv1_cp

        gap_cp = abs(pv1_cp - pv2_cp)

        rows.append({
            "band": band_name, "game_id": game_id, "ply": ply,
            "pv1_cp": pv1_cp, "pv2_cp": pv2_cp, "gap_cp": gap_cp,
        })

        board.push(move)

    return rows


def safe_pool_shutdown(pool, timeout=30):
    """pool.join() has no built-in timeout and can hang if a worker's
    Stockfish subprocess doesn't shut down cleanly. This runs join() in a
    background thread and force-terminates the pool if it doesn't finish
    within `timeout` seconds — guarantees we never get stuck here again."""
    pool.close()
    t = threading.Thread(target=pool.join, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        print(f"  WARNING: pool.join() did not finish within {timeout}s — forcing terminate()")
        pool.terminate()
        pool.join()


def process_band(band_name, pgn_path, limit_games=None):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    suffix = "_gap_TEST.csv" if limit_games else "_gap.csv"
    out_csv = f"{OUTPUT_DIR}/{band_name.replace('+', 'plus')}{suffix}"
    already_done = load_processed_game_ids(out_csv)
    print(f"\n=== {band_name} === resuming with {len(already_done)} games already processed"
          + (f"  [TEST MODE: capped at {limit_games} games]" if limit_games else ""))

    total_games = count_games_fast(pgn_path)
    target_games = min(total_games, limit_games) if limit_games else total_games
    if len(already_done) >= target_games:
        print(f"  Band already fully processed ({len(already_done)}/{target_games} games). Skipping.")
        return

    write_header = not os.path.exists(out_csv)
    f_out = open(out_csv, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f_out, fieldnames=FIELDNAMES)
    if write_header:
        writer.writeheader()

    batch = []
    n_processed_this_run = 0
    start_time = datetime.now()

    def make_pool():
        return mp.Pool(NUM_WORKERS, initializer=_init_worker)

    pool = make_pool()

    def flush_batch(batch_args):
        nonlocal n_processed_this_run, pool
        if not batch_args:
            return
        async_results = [(args, pool.apply_async(process_one_game, (args,))) for args in batch_args]
        for args, ar in async_results:
            try:
                rows = ar.get(timeout=PER_GAME_TIMEOUT_S)
            except mp.TimeoutError:
                print(f"  WARNING: game index {args[1]} timed out after {PER_GAME_TIMEOUT_S}s — "
                      f"restarting worker pool. Will be retried on next run.")
                pool.terminate()
                pool.join()
                pool = make_pool()
                continue
            except Exception as e:
                print(f"  WARNING: game index {args[1]} raised {e!r} — skipping it.")
                continue
            for r in rows:
                writer.writerow(r)
        f_out.flush()
        os.fsync(f_out.fileno())
        n_processed_this_run += len(batch_args)
        elapsed = (datetime.now() - start_time).total_seconds()
        rate = n_processed_this_run / elapsed if elapsed > 0 else 0
        print(f"  ...{n_processed_this_run} games this run "
              f"({rate:.2f} games/sec, elapsed {elapsed/60:.1f} min)")

    for game_idx, game in iter_games(pgn_path):
        if limit_games and game_idx > limit_games:
            break
        game_id = f"{band_name}__{game_idx}"
        if game_id in already_done:
            continue
        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
        pgn_str = game.accept(exporter)
        batch.append((band_name, game_idx, pgn_str))
        if len(batch) >= BATCH_SIZE:
            flush_batch(batch)
            batch = []
    flush_batch(batch)
    safe_pool_shutdown(pool, timeout=30)

    f_out.close()
    print(f"=== {band_name} done. Output: {out_csv}")


def main():
    for band_name, path in FILES.items():
        process_band(band_name, path, limit_games=LIMIT_GAMES_FOR_TEST)

    if LIMIT_GAMES_FOR_TEST:
        print(f"\n{'='*60}\nTEST RUN SANITY CHECK\n{'='*60}")
        import pandas as pd
        for band_name in FILES:
            path = f"{OUTPUT_DIR}/{band_name.replace('+', 'plus')}_gap_TEST.csv"
            if not os.path.exists(path):
                continue
            df = pd.read_csv(path)
            print(f"\n{band_name}  ({len(df):,} rows, {df['game_id'].nunique()} games)")
            print(df["gap_cp"].describe())
            print(f"  gap_cp == 0 (forced moves): {(df['gap_cp'] == 0).mean()*100:.1f}%")
            print(f"  gap_cp < 50 (near-forced/clear): {(df['gap_cp'] < 50).mean()*100:.1f}%")
            print(f"  gap_cp by opening (ply<10) vs later (ply>=10):")
            print(f"    ply<10  mean gap: {df[df['ply']<10]['gap_cp'].mean():.1f}")
            print(f"    ply>=10 mean gap: {df[df['ply']>=10]['gap_cp'].mean():.1f}")


if __name__ == "__main__":
    main()