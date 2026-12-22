"""
Replay every graded PrizePicks hits pick made before the Hits (light pull) challenger went live, pricing the
same line with the light-pull projection. Writes data/backtest/hits_light.csv, which build_results.py adds to
the Hits (light pull) tab as backtest picks (the Results page's "Live only / Live + backtest" dropdown).

    python backtest_hits_light.py

Each projection uses only games before that pick's game (the model's walk replays history date by date), with
the same settings the live challenger uses (config "challengers" -> "hits_light"). Periods:
  tuned  through Nov 13 2026: the picks the light-pull setting was chosen on (flatters it)
  fair   Nov 14 2026 until live tracking started: not used to choose it
"""
import os

import pandas as pd

import build_results as br
import model
import movement
from common import load_config, path

OUT = path("data", "backtest", "hits_light.csv")
TUNED_THROUGH = "2026-11-13"


def main():
    cfg = load_config()
    ch = cfg["challengers"]["hits_light"]
    live = sorted(k[0] for k, (pk, _) in movement._earliest_picks().items() if k[3] == "hits" and pk.get("hits_light"))
    live_from = live[0] if live else "9999-12-31"
    g = br.load_graded()
    g = g[(g.category == "hits") & (g.game_date < live_from) & g.result.isin(["hit", "miss", "push"])]
    print(f"{len(g)} graded hits picks before live tracking started ({live_from}); replaying history...")

    # walk() asks player_mu for each stat of every player-game it records, in the order it records them
    light, orig = [], model.Walker.player_mu

    def pm(self, pid, opp, stat="sog"):
        if stat == "hits":
            light.append(self.player_mu_prior(pid, opp, "hits", ch["prior_toi_sec"])[0])
        return orig(self, pid, opp, stat)

    model.Walker.player_mu = pm
    sk, gm, gk = model.load_history(cfg)
    sdf, _, _ = model.walk(sk, gm, cfg["model"], gk=gk)
    model.Walker.player_mu = orig
    assert len(light) == len(sdf), (len(light), len(sdf))
    sdf["mu_light"] = light
    mu = {(int(a), int(b)): m for a, b, m in zip(sdf.game_id, sdf.player_id, sdf.mu_light) if m is not None}

    rows, missing = [], 0
    for r in g.itertuples():
        m = mu.get((int(float(r.nhl_game_id)), int(float(r.nhl_id))))
        if m is None:
            missing += 1
            continue
        po, pu, _ = model.line_probs(m, float(r.line), ch["nb_r"])
        side, prob = model.pick_side(po, pu)
        rows.append({"game_date": r.game_date, "nhl_game_id": int(float(r.nhl_game_id)), "nhl_id": int(float(r.nhl_id)),
                     "line": float(r.line), "mean": round(float(m), 4), "side": side, "prob": round(float(prob), 4),
                     "period": "tuned" if r.game_date <= TUNED_THROUGH else "fair", "model": ch["model"]})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"wrote {len(out)} backtest picks to {os.path.relpath(OUT, path())} ({missing} without a projection); "
          f"by period: {out.period.value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
