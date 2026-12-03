"""
STAGE 3 — Full-scale feature extraction pipeline.

For all ~74,000 games across the three bands: runs Stockfish over every
move (up to MAX_PLY_PER_GAME), computes cp-loss per move, time-pressure
features from %clk annotations, and writes a per-move feature table.

CRASH SAFETY: results are written to CSV in batches (append mode, flushed
to disk after every batch) so a Colab crash loses at most one batch, not
the whole run. Re-running this script picks up where it left off by
skipping games whose IDs are already in the output CSV.

Parallelism: one Stockfish process per worker (multiprocessing.Pool).
Set NUM_WORKERS to roughly your Colab CPU core count (check with
`import os; os.cpu_count()`).

Setup in Colab:
    !apt-get install -y stockfish -q
    !pip install python-chess -q
"""

import os
import csv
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

STOCKFISH_PATH = os.environ.get("STOCKFISH_PATH", "/usr/games/stockfish")  # [repo] configurable  # verify with `which stockfish`
ANALYSIS_DEPTH = 12
BLUNDER_THRESHOLD_CP = 150
MAX_PLY_PER_GAME = 120          # covers the median+ of even the 2700+ band
BATCH_SIZE = 100                # games per batch; flushed to disk after each
NUM_WORKERS = max(1, (os.cpu_count() or 2) - 1)

FIELDNAMES = [
    "band", "game_id", "white", "black", "white_elo", "black_elo",
    "time_control", "termination", "ply", "mover_color", "mover_username",
    "mover_elo", "opponent_username", "opponent_elo",
    "cp_before", "cp_after", "cp_loss", "is_blunder",
    "clock_after_move_s", "increment_s", "base_time_s",
]


def cp_from_score(score):
    white_score = score.white()
    if white_score.is_mate():
        mate_in = white_score.mate()
        return 10000 if mate_in > 0 else -10000
    return white_score.score()


def parse_time_control(tc_str):
    if "+" not in tc_str:
        return None, None
    try:
        base, inc = tc_str.split("+")
        return int(base), int(inc)
    except ValueError:
        return None, None


def load_processed_game_ids(csv_path):
    """For resuming: read game_ids already written so we don't redo work.
    Uses pandas' fast C parser and only loads the game_id column — the old
    pure-Python csv.DictReader approach was extremely slow on large CSVs
    sitting on a Drive-mounted (FUSE) filesystem."""
    if not os.path.exists(csv_path):
        return set()
    import pandas as pd
    try:
        ids = pd.read_csv(csv_path, usecols=["game_id"])["game_id"]
        return set(ids.unique())
    except Exception as e:
        print(f"  WARNING: fast resume-check failed ({e}), falling back to empty set — "
              f"this will re-process games, but writer opens in append mode so check "
              f"for duplicates afterward if this happens.")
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


_worker_engine = None  # one persistent Stockfish instance per worker process


def _init_worker():
    """Pool initializer: runs once per worker process, opens one Stockfish
    instance that gets reused across all games handled by that worker —
    avoids paying process-start/UCI-handshake cost on every single game."""
    global _worker_engine
    _worker_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)


def process_one_game(args):
    """Runs in a worker process. Reuses the worker's persistent Stockfish instance."""
    global _worker_engine
    band_name, game_idx, game_pgn_str = args
    import io
    game = chess.pgn.read_game(io.StringIO(game_pgn_str))
    if game is None:
        return []

    headers = game.headers
    game_id = f"{band_name}__{game_idx}"
    white, black = headers.get("White", "?"), headers.get("Black", "?")
    try:
        white_elo, black_elo = int(headers.get("WhiteElo", 0)), int(headers.get("BlackElo", 0))
    except ValueError:
        white_elo, black_elo = 0, 0
    tc_str = headers.get("TimeControl", "?")
    base_time, increment = parse_time_control(tc_str)
    termination = headers.get("Termination", "Unknown")

    rows = []
    engine = _worker_engine
    board = game.board()
    prev_cp = None
    node = game

    for ply, move in enumerate(game.mainline_moves()):
        if ply >= MAX_PLY_PER_GAME:
            break
        mover_is_white = board.turn == chess.WHITE

        if prev_cp is None:
            info = engine.analyse(board, chess.engine.Limit(depth=ANALYSIS_DEPTH, time=3.0))
            prev_cp = cp_from_score(info["score"])

        node = node.variations[0] if node.variations else None
        clock_after = None
        if node is not None and node.comment:
            import re
            m = re.search(r'\[%clk\s+(\d+):(\d+):(\d+)\]', node.comment)
            if m:
                h, mi, s = map(int, m.groups())
                clock_after = h * 3600 + mi * 60 + s

        board.push(move)
        info = engine.analyse(board, chess.engine.Limit(depth=ANALYSIS_DEPTH, time=3.0))
        new_cp = cp_from_score(info["score"])

        if mover_is_white:
            cp_loss = max(prev_cp - new_cp, 0)
            mover_username, opp_username = white, black
            mover_elo, opp_elo = white_elo, black_elo
        else:
            cp_loss = max(new_cp - prev_cp, 0)
            mover_username, opp_username = black, white
            mover_elo, opp_elo = black_elo, white_elo

        rows.append({
            "band": band_name, "game_id": game_id, "white": white, "black": black,
            "white_elo": white_elo, "black_elo": black_elo,
            "time_control": tc_str, "termination": termination,
            "ply": ply, "mover_color": "white" if mover_is_white else "black",
            "mover_username": mover_username, "mover_elo": mover_elo,
            "opponent_username": opp_username, "opponent_elo": opp_elo,
            "cp_before": prev_cp, "cp_after": new_cp, "cp_loss": cp_loss,
            "is_blunder": int(cp_loss >= BLUNDER_THRESHOLD_CP),
            "clock_after_move_s": clock_after,
            "increment_s": increment, "base_time_s": base_time,
        })
        prev_cp = new_cp

    return rows


def count_games_fast(path):
    """Cheap text-scan game count (counts '[Event' header lines) — much
    faster than fully parsing every game with chess.pgn.read_game."""
    n = 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("[Event"):
                n += 1
    return n


def process_band(band_name, pgn_path):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_csv = f"{OUTPUT_DIR}/{band_name.replace('+', 'plus')}_features.csv"
    already_done = load_processed_game_ids(out_csv)
    print(f"\n=== {band_name} === resuming with {len(already_done)} games already processed")

    total_games = count_games_fast(pgn_path)
    if len(already_done) >= total_games:
        print(f"  Band already fully processed ({len(already_done)}/{total_games} games). Skipping.")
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
                rows = ar.get(timeout=90)  # generous per-game safety net
            except mp.TimeoutError:
                print(f"  WARNING: game index {args[1]} timed out after 90s — "
                      f"restarting worker pool. This game will be retried on the next run.")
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
        game_id = f"{band_name}__{game_idx}"
        if game_id in already_done:
            continue
        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
        pgn_str = game.accept(exporter)
        batch.append((band_name, game_idx, pgn_str))
        if len(batch) >= BATCH_SIZE:
            flush_batch(batch)
            batch = []
    flush_batch(batch)  # final partial batch
    pool.close()
    pool.join()

    f_out.close()
    print(f"=== {band_name} done. Output: {out_csv}")


def main():
    for band_name, path in FILES.items():
        process_band(band_name, path)


if __name__ == "__main__":
    main()