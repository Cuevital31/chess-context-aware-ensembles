"""
STAGE 5 — Chess structural features (no Stockfish, python-chess only).

For every move (the pre-move position), computes:
  - material balance (normalized), both colors + diff + mover-perspective diff
  - mobility (legal move count), both colors + diff + mover-perspective diff
    NOTE: opponent mobility is computed by flipping board.turn on a copy —
    this is a standard approximation but can be slightly inaccurate if the
    side to move is in check (flipping turn doesn't reflect real threats).
    Documented as a limitation in the paper's methodology section.
  - king danger score (squares around king attacked by the opponent),
    both colors + mover/opponent versions
  - passed pawn count, both colors + mover-perspective diff
  - doubled pawn count, both colors + mover-perspective diff

Much lighter than Stages 3/4 — pure Python, no external engine subprocess,
so no hang risk. Still resumable/crash-safe via incremental CSV writes.

Setup in Colab:
    !pip install python-chess pandas -q
"""

import os
import csv
import io
import chess
import chess.pgn
import multiprocessing as mp
from datetime import datetime

DATA_DIR = os.environ.get("CCE_RAW_DIR", "data/raw_games")  # [repo] was Colab Drive path
OUTPUT_DIR = os.environ.get("CCE_FEATURES_DIR", "data/features")  # [repo] was Colab Drive path

FILES = {
    "1700-2200": f"{DATA_DIR}/band_1700_2200.pgn",
    "2201-2700": f"{DATA_DIR}/band_2201_2700.pgn",
    "2700+":     f"{DATA_DIR}/band_2700_plus_DUMPSCAN.pgn",
}

MAX_PLY_PER_GAME = 120          # matches Stages 3 & 4
BATCH_SIZE = 200                # bigger batches OK — this is fast, no engine I/O
NUM_WORKERS = max(1, (os.cpu_count() or 2) - 1)

PIECE_VALUES = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
}
MAX_MATERIAL_ONE_SIDE = 39  # 8p+2n+2b+2r+1q = 8+6+6+10+9

FIELDNAMES = [
    "band", "game_id", "ply",
    "material_white", "material_black", "material_diff", "material_diff_norm",
    "material_diff_mover", "material_diff_mover_norm",
    "mobility_white", "mobility_black", "mobility_diff", "mobility_diff_mover",
    "king_danger_white", "king_danger_black", "king_danger_mover", "king_danger_opponent",
    "passed_pawns_white", "passed_pawns_black", "passed_pawns_diff_mover",
    "doubled_pawns_white", "doubled_pawns_black", "doubled_pawns_diff_mover",
]


def material_value(board, color):
    total = 0
    for piece_type, value in PIECE_VALUES.items():
        total += value * len(board.pieces(piece_type, color))
    return total


def mobility(board, color):
    """Legal move count for `color`. If it's not that color's turn, flips
    a COPY of the board's turn to estimate it — standard approximation,
    can be slightly off when the actual side to move is in check."""
    if board.turn == color:
        return board.legal_moves.count()
    b2 = board.copy(stack=False)
    b2.turn = color
    try:
        return b2.legal_moves.count()
    except Exception:
        return 0


def king_danger(board, color):
    """Count of squares in the king's 3x3 neighborhood (incl. its own
    square) that are attacked by the OPPONENT — a simple king-safety proxy."""
    king_sq = board.king(color)
    if king_sq is None:
        return 0
    opponent = not color
    danger = 0
    king_file, king_rank = chess.square_file(king_sq), chess.square_rank(king_sq)
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            f, r = king_file + df, king_rank + dr
            if 0 <= f <= 7 and 0 <= r <= 7:
                sq = chess.square(f, r)
                if board.is_attacked_by(opponent, sq):
                    danger += 1
    return danger


def passed_pawns(board, color):
    """Count pawns of `color` with no enemy pawns on the same or adjacent
    files ahead of them (i.e., unopposed on their path to promotion)."""
    opponent = not color
    own_pawns = board.pieces(chess.PAWN, color)
    enemy_pawns = board.pieces(chess.PAWN, opponent)
    count = 0
    for sq in own_pawns:
        f, r = chess.square_file(sq), chess.square_rank(sq)
        is_passed = True
        for enemy_sq in enemy_pawns:
            ef, er = chess.square_file(enemy_sq), chess.square_rank(enemy_sq)
            if abs(ef - f) > 1:
                continue
            if color == chess.WHITE and er > r:
                is_passed = False
                break
            if color == chess.BLACK and er < r:
                is_passed = False
                break
        if is_passed:
            count += 1
    return count


def doubled_pawns(board, color):
    """Sum over files of max(0, pawn_count_on_file - 1)."""
    pawns = board.pieces(chess.PAWN, color)
    file_counts = [0] * 8
    for sq in pawns:
        file_counts[chess.square_file(sq)] += 1
    return sum(max(0, c - 1) for c in file_counts)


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


def process_one_game(args):
    band_name, game_idx, game_pgn_str = args
    game = chess.pgn.read_game(io.StringIO(game_pgn_str))
    if game is None:
        return []

    game_id = f"{band_name}__{game_idx}"
    rows = []
    board = game.board()

    for ply, move in enumerate(game.mainline_moves()):
        if ply >= MAX_PLY_PER_GAME:
            break

        mover_color = board.turn

        mat_w = material_value(board, chess.WHITE)
        mat_b = material_value(board, chess.BLACK)
        mat_diff = mat_w - mat_b
        mat_diff_mover = mat_diff if mover_color == chess.WHITE else -mat_diff

        mob_w = mobility(board, chess.WHITE)
        mob_b = mobility(board, chess.BLACK)
        mob_diff = mob_w - mob_b
        mob_diff_mover = mob_diff if mover_color == chess.WHITE else -mob_diff

        kd_w = king_danger(board, chess.WHITE)
        kd_b = king_danger(board, chess.BLACK)
        kd_mover = kd_w if mover_color == chess.WHITE else kd_b
        kd_opponent = kd_b if mover_color == chess.WHITE else kd_w

        pp_w = passed_pawns(board, chess.WHITE)
        pp_b = passed_pawns(board, chess.BLACK)
        pp_diff_mover = (pp_w - pp_b) if mover_color == chess.WHITE else (pp_b - pp_w)

        dp_w = doubled_pawns(board, chess.WHITE)
        dp_b = doubled_pawns(board, chess.BLACK)
        dp_diff_mover = (dp_w - dp_b) if mover_color == chess.WHITE else (dp_b - dp_w)

        rows.append({
            "band": band_name, "game_id": game_id, "ply": ply,
            "material_white": mat_w, "material_black": mat_b,
            "material_diff": mat_diff, "material_diff_norm": mat_diff / MAX_MATERIAL_ONE_SIDE,
            "material_diff_mover": mat_diff_mover,
            "material_diff_mover_norm": mat_diff_mover / MAX_MATERIAL_ONE_SIDE,
            "mobility_white": mob_w, "mobility_black": mob_b,
            "mobility_diff": mob_diff, "mobility_diff_mover": mob_diff_mover,
            "king_danger_white": kd_w, "king_danger_black": kd_b,
            "king_danger_mover": kd_mover, "king_danger_opponent": kd_opponent,
            "passed_pawns_white": pp_w, "passed_pawns_black": pp_b,
            "passed_pawns_diff_mover": pp_diff_mover,
            "doubled_pawns_white": dp_w, "doubled_pawns_black": dp_b,
            "doubled_pawns_diff_mover": dp_diff_mover,
        })

        board.push(move)

    return rows


def process_band(band_name, pgn_path):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_csv = f"{OUTPUT_DIR}/{band_name.replace('+', 'plus')}_chess_features.csv"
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

    def flush_batch(batch_args, pool):
        nonlocal n_processed_this_run
        if not batch_args:
            return
        for rows in pool.imap_unordered(process_one_game, batch_args):
            for r in rows:
                writer.writerow(r)
        f_out.flush()
        os.fsync(f_out.fileno())
        n_processed_this_run += len(batch_args)
        elapsed = (datetime.now() - start_time).total_seconds()
        rate = n_processed_this_run / elapsed if elapsed > 0 else 0
        print(f"  ...{n_processed_this_run} games this run "
              f"({rate:.2f} games/sec, elapsed {elapsed/60:.1f} min)")

    with mp.Pool(NUM_WORKERS) as pool:
        for game_idx, game in iter_games(pgn_path):
            game_id = f"{band_name}__{game_idx}"
            if game_id in already_done:
                continue
            exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
            pgn_str = game.accept(exporter)
            batch.append((band_name, game_idx, pgn_str))
            if len(batch) >= BATCH_SIZE:
                flush_batch(batch, pool)
                batch = []
        flush_batch(batch, pool)

    f_out.close()
    print(f"=== {band_name} done. Output: {out_csv}")


def main():
    for band_name, path in FILES.items():
        process_band(band_name, path)


if __name__ == "__main__":
    main()