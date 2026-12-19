"""
Per-game faceoffs won / taken -> data/history/skater_faceoffs.csv, counted from NHL play-by-play.

    python fo_backfill.py                       # every game in data/history/games.csv (~3,300 requests, 20-30 min)
    python fo_backfill.py --start 2026-12-12    # a recent window (what the daily Action does)
    python fo_backfill.py --start 2026-12-01 --check   # also compare with the counts already in the file

Source: api-web.nhle.com/v1/gamecenter/<game id>/play-by-play, the same NHL site as the box scores.
Every "faceoff" event names its winner (winningPlayerId) and loser (losingPlayerId). Until Dec 2026 this
used the NHL stats site's faceoff report (api.nhle.com/stats/.../faceoffwins), which changed twice and then
started refusing requests (400 Bad Request).

Every skater who played is listed (0 / 0 if he took no faceoffs), like the old report, so grading can tell
"took none" from "didn't play". Rows for re-fetched games replace old ones; everything else is kept. Team
comes from the box-score history (skater_games.csv).
"""
import argparse
import os
import time
from collections import Counter

import pandas as pd

from common import HIST_DIR, NHL_BASE, get_json

OUT = os.path.join(HIST_DIR, "skater_faceoffs.csv")


def count_faceoffs(data):
    """play-by-play JSON -> {player_id: (won, taken)}."""
    won, taken = Counter(), Counter()
    for p in data.get("plays") or []:
        if p.get("typeDescKey") != "faceoff":
            continue
        d = p.get("details") or {}
        w, l = d.get("winningPlayerId"), d.get("losingPlayerId")
        if w:
            won[int(w)] += 1
            taken[int(w)] += 1
        if l:
            taken[int(l)] += 1
    return {pid: (won[pid], taken[pid]) for pid in taken}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-10-01")
    ap.add_argument("--sleep", type=float, default=0.15)
    ap.add_argument("--check", action="store_true", help="compare with the counts already saved before replacing them")
    a = ap.parse_args()

    games = pd.read_csv(os.path.join(HIST_DIR, "games.csv"), usecols=["game_id", "date", "game_type"])
    games = games[(games.date >= a.start) & games.game_type.isin([2, 3])].sort_values(["date", "game_id"])
    box = pd.read_csv(os.path.join(HIST_DIR, "skater_games.csv"), usecols=["game_id", "player_id", "team", "toi_sec"])
    team_of = {(g, p): t for g, p, t in zip(box.game_id, box.player_id, box.team)}
    played = box[box.toi_sec > 0].groupby("game_id").player_id.apply(list).to_dict()
    old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(
        columns=["game_id", "player_id", "date", "team", "fo_won", "fo_taken"])
    print(f"{len(games)} games from {a.start} to fetch")

    rows, fails, empty = [], [], []
    for n, g in enumerate(games.itertuples(), 1):
        try:
            data = get_json(f"{NHL_BASE}/gamecenter/{g.game_id}/play-by-play") or {}
        except Exception as e:
            fails.append(g.game_id)
            print(f"  {g.game_id}: fetch failed ({e})")
            continue
        counts = count_faceoffs(data)
        if not counts:
            empty.append(g.game_id)
        if counts:
            for pid in played.get(g.game_id, []):
                counts.setdefault(int(pid), (0, 0))
        for pid, (w, t) in counts.items():
            rows.append({"game_id": g.game_id, "player_id": pid, "date": g.date,
                         "team": team_of.get((g.game_id, pid), ""), "fo_won": w, "fo_taken": t})
        if n % 100 == 0 or n == len(games):
            print(f"  {n}/{len(games)} games ({g.date})")
        time.sleep(a.sleep)

    new = pd.DataFrame(rows)
    if a.check and not new.empty and not old.empty:
        m = new.merge(old, on=["game_id", "player_id"], how="inner", suffixes=("", "_old"))
        if len(m):
            print(f"\nCHECK vs saved counts: {m.game_id.nunique()} games overlap; won matches {(m.fo_won == m.fo_won_old).mean():.1%}, "
                  f"taken matches {(m.fo_taken == m.fo_taken_old).mean():.1%} of player-games")
    if not new.empty:
        old = old[~old["game_id"].isin(new["game_id"])]
        out = pd.concat([old, new], ignore_index=True)
    else:
        out = old
    if out.empty:
        print("no rows")
        return 0
    out = out.sort_values(["date", "game_id", "team", "player_id"], kind="stable")
    out.to_csv(OUT + ".tmp", index=False)
    os.replace(OUT + ".tmp", OUT)

    # ---- sanity checks (paste this back)
    print(f"\n=== SUMMARY === {len(out)} rows, {out['game_id'].nunique()} games, {out['date'].min()} .. {out['date'].max()}")
    print(f"fetch failures: {len(fails)}  games with no faceoff events: {len(empty)} {empty[:10]}")
    print(f"won <= taken: {(out.fo_won <= out.fo_taken).mean():.1%}")
    per_game = out.groupby("game_id").agg(won=("fo_won", "sum"), taken=("fo_taken", "sum"))
    print(f"per game: faceoffs {per_game.won.mean():.1f}; taken = 2 x won: {(per_game.taken == 2 * per_game.won).mean():.1%}")
    missing = (~box.game_id.drop_duplicates().isin(out.game_id)).sum()
    print(f"boxscore games with no faceoff rows: {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
