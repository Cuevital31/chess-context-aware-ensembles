"""
FAST Lichess dump scanner — bands 1700-2200 and 2201-2700 only.
No python-chess. Pure text parsing: headers only + raw movetext passthrough.
This should be ~10-30x faster than the python-chess version because it
never validates/plays moves, just reads header lines and copies text.

Usage in Colab:
    !pip install requests zstandard -q
    (kill/restart your old cell first — don't run both at once)
"""

import io
import os
import re
import time
import requests
import zstandard as zstd
from collections import defaultdict

BANDS = {
    "band_1700_2200": (1700, 2200),
    "band_2201_2700": (2201, 2700),
    "band_2700_plus_DUMPSCAN": (2701, 9999),
}
TARGET_GAMES_PER_BAND = 20000
MAX_GAMES_PER_PLAYER = {
    "band_1700_2200": 8,
    "band_2201_2700": 10,
    "band_2700_plus_DUMPSCAN": 30,  # kept low on purpose to force diversity in this rare band
}
MIN_PLIES = 20  # approx, via move-number token count * 2

DUMP_URLS = [
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-06.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-05.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-04.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-03.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-02.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-01.pgn.zst",
]
# Note: TARGET_GAMES_PER_BAND=20000 for band_2700_plus_DUMPSCAN is an
# exploratory ceiling, not a realistic guarantee — the known population in
# this band is small (~150-300 accounts worldwide). This run's real goal is
# to see how many DISTINCT players a multi-month dump scan turns up compared
# to the leaderboard/API method (102 players), not to force-fill 20000 games.
# It's fine (expected) if this stops early via "ran out of configured months"
# — just check the final distinct_players number in the report.

OUTPUT_DIR = os.environ.get("CCE_RAW_DIR", "data/raw_games")  # [repo] was Colab Drive path

band_game_count = defaultdict(int)
# band_1700_2200 and band_2201_2700 already reached target in a previous run —
# mark them as pre-filled so this run does NOT touch those files again
# (avoids appending duplicate games on re-scan).
band_game_count["band_1700_2200"] = TARGET_GAMES_PER_BAND
band_game_count["band_2201_2700"] = TARGET_GAMES_PER_BAND

band_player_games = defaultdict(lambda: defaultdict(int))
band_writers = {}
HEADER_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]$')
MOVE_NUM_RE = re.compile(r'\d+\.')


def band_for_elo(avg_elo):
    for name, (lo, hi) in BANDS.items():
        if lo <= avg_elo <= hi:
            return name
    return None


def bands_done():
    return all(band_game_count[b] >= TARGET_GAMES_PER_BAND for b in BANDS)


def get_writer(band):
    if band not in band_writers:
        band_writers[band] = open(f"{OUTPUT_DIR}/{band}.pgn", "a", encoding="utf-8")
    return band_writers[band]


def report():
    print("=== STATUS ===")
    for b in BANDS:
        print(f"  {b:20s} games={band_game_count[b]:5d}  distinct_players={len(band_player_games[b]):5d}")


def process_dump(url):
    print(f"\n--- {url} ---")
    start = time.time()
    n_games = 0
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(r.raw) as reader:
            text = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")

            headers = {}
            movetext_lines = []
            in_movetext = False

            for line in text:
                line = line.rstrip("\n")

                if line.startswith("["):
                    if in_movetext:
                        # we just finished a game block, flush it
                        _handle_game(headers, movetext_lines)
                        headers, movetext_lines, in_movetext = {}, [], False
                        n_games += 1
                        if n_games % 300000 == 0:
                            elapsed = time.time() - start
                            rate = n_games / elapsed
                            print(f"  scanned {n_games}  ({rate:.0f} games/sec)")
                            report()
                        if bands_done():
                            print("Both bands filled, stopping this dump early.")
                            return
                    m = HEADER_RE.match(line)
                    if m:
                        headers[m.group(1)] = m.group(2)
                elif line == "":
                    if headers and not in_movetext:
                        in_movetext = True  # next non-blank lines are movetext
                elif in_movetext:
                    movetext_lines.append(line)

            # flush last game in stream
            if headers:
                _handle_game(headers, movetext_lines)

    elapsed = time.time() - start
    print(f"Finished dump: {n_games} games scanned in {elapsed/3600:.2f} h "
          f"({n_games/elapsed:.0f} games/sec)")
    report()


def _handle_game(headers, movetext_lines):
    if "Blitz" not in headers.get("Event", ""):
        return
    try:
        welo = int(headers.get("WhiteElo", 0))
        belo = int(headers.get("BlackElo", 0))
    except ValueError:
        return

    avg_elo = (welo + belo) / 2
    band = band_for_elo(avg_elo)
    if band is None or band_game_count[band] >= TARGET_GAMES_PER_BAND:
        return

    white, black = headers.get("White"), headers.get("Black")
    cap = MAX_GAMES_PER_PLAYER[band]
    if band_player_games[band][white] >= cap or band_player_games[band][black] >= cap:
        return

    movetext = " ".join(movetext_lines)
    n_full_moves = len(MOVE_NUM_RE.findall(movetext))
    if n_full_moves * 2 < MIN_PLIES:
        return

    w = get_writer(band)
    for k, v in headers.items():
        w.write(f'[{k} "{v}"]\n')
    w.write("\n" + movetext + "\n\n")

    band_game_count[band] += 1
    band_player_games[band][white] += 1
    band_player_games[band][black] += 1


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for url in DUMP_URLS:
        process_dump(url)
        if bands_done():
            print("\nBoth bands reached target.")
            break
    for w in band_writers.values():
        w.close()
    report()


if __name__ == "__main__":
    main()