"""
Shot attempts from NHL play-by-play -> data/history/skater_attempts.csv (one row per skater per game).

    python pbp_backfill.py                     # every game in data/history/games.csv not done yet (~3,300 requests, 20-30 min)
    python pbp_backfill.py --start 2026-12-01  # only games from a date

Source: api-web.nhle.com/v1/gamecenter/<game id>/play-by-play (the same NHL site the daily run uses).
Raw events are NOT stored; each game is boiled down to, per skater who took or blocked a shot:

  att          all shot attempts (on goal incl. goals, missed, blocked by the other team)
  sog_pbp      shots on goal incl. goals, counted from the events (checked against the box score)
  missed       missed the net (incl. hitting the post / crossbar)
  blocked_by   his attempts blocked by the other team
  att_5v5      attempts at 5-on-5 (both goalies in)
  blocks_pbp   shots he blocked (checked against the box score's blocked)

Shootouts are left out. The script is resumable (games already in the file are skipped) and saves
every 100 games.
"""
import argparse
import os
import time
from collections import Counter, defaultdict

import pandas as pd

from common import HIST_DIR, NHL_BASE, get_json

OUT = os.path.join(HIST_DIR, "skater_attempts.csv")
FIELDS = ["game_id", "date", "player_id", "att", "sog_pbp", "missed", "blocked_by", "att_5v5", "blocks_pbp"]
SHOT_TYPES = {"shot-on-goal": "sog", "goal": "sog", "missed-shot": "missed", "blocked-shot": "blocked"}


def is_5v5(code):
    """situationCode is 4 digits: away goalie in, away skaters, home skaters, home goalie in."""
    return str(code) == "1551"


def summarize(gid, date, data):
    plays = data.get("plays") or []
    c = defaultdict(Counter)
    for p in plays:
        kind = SHOT_TYPES.get(p.get("typeDescKey"))
        if not kind:
            continue
        if ((p.get("periodDescriptor") or {}).get("periodType") or "") == "SO":
            continue
        d = p.get("details") or {}
        shooter = d.get("shootingPlayerId") or d.get("scoringPlayerId")
        if shooter:
            s = c[int(shooter)]
            s["att"] += 1
            s["sog_pbp"] += kind == "sog"
            s["missed"] += kind == "missed"
            s["blocked_by"] += kind == "blocked"
            s["att_5v5"] += is_5v5(p.get("situationCode"))
        if kind == "blocked" and d.get("blockingPlayerId"):
            c[int(d["blockingPlayerId"])]["blocks_pbp"] += 1
    return [{"game_id": gid, "date": date, "player_id": pid, **{f: int(v.get(f, 0)) for f in FIELDS[3:]}}
            for pid, v in c.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-10-01")
    ap.add_argument("--sleep", type=float, default=0.15)
    a = ap.parse_args()

    games = pd.read_csv(os.path.join(HIST_DIR, "games.csv"), usecols=["game_id", "date", "game_type"])
    games = games[(games.date >= a.start) & games.game_type.isin([2, 3])].sort_values(["date", "game_id"])
    old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=FIELDS)
    done = set(old.game_id) if not old.empty else set()
    todo = games[~games.game_id.isin(done)]
    print(f"{len(games)} games from {a.start}; {len(todo)} to fetch ({len(done)} already in {os.path.relpath(OUT)})")

    new, fails, empty = [], [], []
    for n, g in enumerate(todo.itertuples(), 1):
        try:
            data = get_json(f"{NHL_BASE}/gamecenter/{g.game_id}/play-by-play") or {}
        except Exception as e:
            fails.append(g.game_id)
            print(f"  {g.game_id}: fetch failed ({e})")
            continue
        if n == 1:
            kinds = Counter(p.get("typeDescKey") for p in data.get("plays") or [])
            print("  event types in the first game:", dict(kinds.most_common(20)))
            shot = next((p for p in data.get("plays") or [] if p.get("typeDescKey") == "shot-on-goal"), None)
            if shot:
                print("  a shot event's fields:", sorted((shot.get("details") or {}).keys()), "| situationCode:", shot.get("situationCode"))
        rows = summarize(g.game_id, g.date, data)
        if not rows:
            empty.append(g.game_id)
        new += rows
        if n % 100 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)} games ({g.date})")
            out = pd.concat([old, pd.DataFrame(new, columns=FIELDS)], ignore_index=True)
            out.to_csv(OUT + ".tmp", index=False)
            os.replace(OUT + ".tmp", OUT)
        time.sleep(a.sleep)

    out = pd.concat([old, pd.DataFrame(new, columns=FIELDS)], ignore_index=True)
    if out.empty:
        print("no rows")
        return 0
    out = out.drop_duplicates(["game_id", "player_id"], keep="last").sort_values(["date", "game_id", "player_id"])
    out.to_csv(OUT + ".tmp", index=False)
    os.replace(OUT + ".tmp", OUT)

    # ---- sanity checks (paste this back)
    print(f"\n=== SUMMARY === {len(out)} rows, {out.game_id.nunique()} games, {out.date.min()} .. {out.date.max()}")
    print(f"fetch failures: {len(fails)}  games with no shot events: {len(empty)} {empty[:10]}")
    pg = out.groupby("game_id")[["att", "sog_pbp", "missed", "blocked_by", "att_5v5"]].sum()
    print("per game (both teams):", pg.mean().round(1).to_dict())
    box = pd.read_csv(os.path.join(HIST_DIR, "skater_games.csv"), usecols=["game_id", "player_id", "sog", "blocked"])
    m = box.merge(out, on=["game_id", "player_id"], how="left").fillna(0)
    m = m[m.game_id.isin(out.game_id)]
    print(f"shots on goal match the box score: {(m.sog == m.sog_pbp).mean():.1%} of player-games; "
          f"blocks match: {(m.blocked == m.blocks_pbp).mean():.1%}")
    print(f"attempts per shot on goal: {out.att.sum() / max(out.sog_pbp.sum(), 1):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
