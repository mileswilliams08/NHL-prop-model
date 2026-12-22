"""
data/graded_results.csv (+ data/excluded_picks.csv) -> docs/data/results.json for the Results page,
and a printed summary for the Action log.

Every non-void, non-excluded pick goes to the page as a compact row; the page filters and computes
everything in the browser. "Headline" picks (standard line, adjusted_odds False, headline prop) are
kept apart from "experimental" ones everywhere.

The printed summary is the market test from the PGA lessons:
  * model hit rate vs blind Over and blind Under on the same lines
  * calibration by the model's pick probability
  * slope of (actual - line) on (model mean - line): 1 means the model's disagreement with the line
    is fully real, 0 means it carries no signal. Reported with its standard error.
"""
import os

import numpy as np
import pandas as pd

import model
import movement
import pairs
from common import BOOKS, EXCLUDED_PATH, GRADED_PATH, load_config, norm_name, path, write_json

BUCKETS = [(0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 0.70), (0.70, 0.80), (0.80, 1.01)]


def load_graded(graded_path=GRADED_PATH):
    if not os.path.exists(graded_path):
        return pd.DataFrame()
    df = pd.read_csv(graded_path, dtype={"nhl_id": str, "nhl_game_id": str})
    for c in ("line", "model_mean", "p_over", "p_under", "prob", "actual"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def classify(df, cfg):
    """Headline vs experimental is decided from config.json at build time (not the value stored
    when the pick was made), so changing the rule re-sorts every past pick consistently."""
    adj = df["adjusted_odds"].astype(str).str.lower().eq("true")
    head_prop = df["category"].map(lambda c: bool(cfg["props"].get(c, {}).get("headline")))
    df["headline"] = head_prop & ~(adj & bool(cfg.get("headline_requires_unadjusted")))
    return df


def exclusion_keys():
    if not os.path.exists(EXCLUDED_PATH):
        return set()
    ex = pd.read_csv(EXCLUDED_PATH, dtype=str).fillna("")
    return {(r.game_date, norm_name(r.player), r.category.lower()) for r in ex.itertuples()}


def apply_exclusions(df):
    if df.empty or not os.path.exists(EXCLUDED_PATH):
        return df, 0
    keys = exclusion_keys()
    mask = df.apply(lambda r: (str(r["game_date"]), norm_name(r["player"]), str(r["category"]).lower()) in keys, axis=1)
    return df[~mask].copy(), int(mask.sum())


def slope(sub):
    x = (sub["model_mean"] - sub["line"]).to_numpy()
    y = (sub["actual"] - sub["line"]).to_numpy()
    if len(x) < 10 or np.var(x) == 0:
        return None
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    b = ((x - xm) * (y - ym)).sum() / sxx
    resid = y - (ym + b * (x - xm))
    se = float(np.sqrt((resid ** 2).sum() / (len(x) - 2) / sxx))
    return float(b), se


def rate(results):
    dec = [r for r in results if r in ("hit", "miss")]
    return (sum(r == "hit" for r in dec) / len(dec), len(dec)) if dec else (None, 0)


def print_summary(name, sub):
    if sub.empty:
        print(f"{name}: no graded picks yet")
        return
    m, n = rate(sub["result"])
    o, _ = rate(sub["blind_over"])
    u, _ = rate(sub["blind_under"])
    f = lambda v: "-" if v is None else f"{v:.1%}"
    print(f"{name}: n={n}  model {f(m)}  blind Over {f(o)}  blind Under {f(u)}"
          + ("   (n < 100: don't recalibrate yet)" if n < 100 else ""))
    for lo, hi in BUCKETS:
        b = sub[(sub["prob"] >= lo) & (sub["prob"] < hi)]
        if len(b):
            hr, bn = rate(b["result"])
            print(f"   raw {lo:.0%}-{min(hi, 1):.0%}: n={bn:4d}  avg raw prob {b['prob'].mean():.3f}  hit {f(hr)}")
    s = slope(sub)
    if s:
        print(f"   slope (actual-line) on (mean-line): {s[0]:.2f} +/- {1.96 * s[1]:.2f} (95% CI)")


_TIER_CACHE = {}


def tier_lookup():
    """(game_date, nhl_game_id, nhl_id) -> "Top" / "Mid" / "Depth" for the Results page Tier filter.
    The tier stored on the pick when it was made (earliest snapshot) wins; older picks, made before
    tiers were stored, and Underdog picks get the same rule rebuilt from history (pairs.pregame_ranks:
    rank in the team's ice-time order over the previous 10 games)."""
    if "map" in _TIER_CACHE:
        return _TIER_CACHE["map"]
    import tiers
    out = {}
    try:
        for (d, gid, pid, cat), (pk, _) in movement._earliest_picks().items():
            if pk.get("tier"):
                out[(d, gid, pid)] = (pk["tier"], pk.get("tier_rank") or "")
    except Exception as e:
        print(f"tier lookup from snapshots failed: {e!r}")
    _TIER_CACHE["ranks"] = pairs.pregame_ranks()
    _TIER_CACHE["map"] = out
    _TIER_CACHE["tier"] = tiers._tier
    return out


def tier_info(d, gid, pid, cat):
    """(tier label, exact rank like "F3" / "D5") for one graded row; ("Goalie", "") for saves, ("", "") unknown."""
    if cat == "saves":
        return "Goalie", ""
    try:
        gid, pid = str(int(float(gid))), str(int(float(pid)))
    except (TypeError, ValueError):
        return "", ""
    t = tier_lookup().get((str(d), gid, pid))
    rk = _TIER_CACHE["ranks"].get((gid, pid))
    if t:
        return t[0], t[1] or rk or ""
    return (_TIER_CACHE["tier"](rk[0], int(rk[1:])), rk) if rk else ("", "")


_L10 = {}


def hits_l10(gid, pid):
    """Pre-game average hits over the player's previous 10 games (5+ needed), for the hits caution flag."""
    if "map" not in _L10:
        sk = pd.read_csv(os.path.join("data", "history", "skater_games.csv"),
                         usecols=["game_id", "date", "player_id", "toi_sec", "hits"])
        sk = sk[sk.toi_sec > 0].sort_values(["player_id", "date", "game_id"])
        sk["l10"] = sk.groupby("player_id").hits.transform(lambda x: x.shift(1).rolling(10, min_periods=5).mean())
        sk = sk.dropna(subset=["l10"])
        _L10["map"] = {(str(g), str(p)): round(float(v), 2) for g, p, v in zip(sk.game_id, sk.player_id, sk.l10)}
    try:
        return _L10["map"].get((str(int(float(gid))), str(int(float(pid)))))
    except (TypeError, ValueError):
        return None


def tier_fields(d, gid, pid, cat):
    """{"tr": tier, "rk": rank} for a results row (Tier filter / rank breakdown on the Results page)."""
    t, r = tier_info(d, gid, pid, cat)
    out = {"tr": t, "rk": r}
    if cat == "hits":
        l10 = hits_l10(gid, pid)
        if l10 is not None:
            out["l10"] = l10
    return out


def tier_for(d, gid, pid, cat):
    return tier_info(d, gid, pid, cat)[0]


def build_shadow(graded, k, field="shadow", label="LightGBM"):
    """Official vs a challenger's pick on the same line, from each pick's earliest snapshot. field = where the
    challenger is stored on the pick ("shadow" = LightGBM, or a key from config "challengers")."""
    res = {(str(r.game_date), str(r.nhl_game_id), str(r.nhl_id), r.category): r for r in graded.itertuples()}
    out = []
    for key, (pk, _) in movement._earliest_picks().items():
        sh = pk.get(field)
        r = res.get(key)
        if not sh or r is None or r.result not in ("hit", "miss", "push"):
            continue
        a, L = float(r.actual), float(r.line)
        sx = "p" if a == L else ("h" if (a > L) == (sh["side"] == "over") else "m")
        out.append({"d": key[0], "c": key[3], "pl": r.player, "tm": r.team, "l": L, "a": round(a, 2),
                    "s": r.side, "x": {"hit": "h", "miss": "m", "push": "p"}[r.result],
                    "p": round(0.5 + k * (float(r.prob) - 0.5), 4), "pr": round(float(r.prob), 4), "m": round(float(r.model_mean), 3),
                    "ss": sh["side"], "sx": sx, "sp": round(0.5 + k * (sh["prob"] - 0.5), 4), "spr": sh["prob"],
                    "sm": sh["mean"], "ox": {"hit": "h", "miss": "m", "push": "p"}.get(r.blind_over, "p"),
                    "ux": {"hit": "h", "miss": "m", "push": "p"}.get(r.blind_under, "p"), "v": sh.get("model"),
                    **tier_fields(key[0], key[1], key[2], key[3])})
    if out:
        dec = [o for o in out if o["x"] != "p"]
        cur = sum(o["x"] == "h" for o in dec) / max(1, len(dec))
        shd = sum(o["sx"] == "h" for o in out if o["sx"] != "p") / max(1, sum(o["sx"] != "p" for o in out))
        dis = [o for o in out if o["s"] != o["ss"]]
        print(f"{label.upper()}: {len(out)} graded picks; current {cur:.1%} vs {label} {shd:.1%}; "
              f"they disagreed on {len(dis)}")
    return out


def backtest_rows(graded, k, csv_path):
    """Challenger backtest picks (e.g. data/backtest/hits_light.csv from backtest_hits_light.py) in the same row
    format as build_shadow, graded on the same lines, marked with "bt": "tuned" or "fair"."""
    if not os.path.exists(csv_path):
        return []
    bt = pd.read_csv(csv_path)
    res = {(str(r.game_date), str(int(float(r.nhl_game_id))), str(int(float(r.nhl_id))), r.category): r
           for r in graded.itertuples() if r.category == "hits"}
    code = {"hit": "h", "miss": "m", "push": "p"}
    out = []
    for b in bt.itertuples():
        key = (str(b.game_date), str(b.nhl_game_id), str(b.nhl_id), "hits")
        r = res.get(key)
        if r is None or r.result not in code:
            continue
        a, L = float(r.actual), float(r.line)
        sx = "p" if a == L else ("h" if (a > L) == (b.side == "over") else "m")
        out.append({"d": key[0], "c": "hits", "pl": r.player, "tm": r.team, "l": L, "a": round(a, 2), "s": r.side,
                    "x": code[r.result], "p": round(0.5 + k * (float(r.prob) - 0.5), 4), "pr": round(float(r.prob), 4),
                    "m": round(float(r.model_mean), 3), "ss": b.side, "sx": sx, "sp": round(0.5 + k * (b.prob - 0.5), 4),
                    "spr": float(b.prob), "sm": float(b.mean), "ox": code.get(r.blind_over, "p"), "ux": code.get(r.blind_under, "p"),
                    "v": b.model, "bt": b.period, **tier_fields(key[0], key[1], key[2], "hits")})
    print(f"  backtest: {len(out)} replayed picks from {os.path.relpath(csv_path)}")
    return out


def build_graded_pairs(cfg, graded, k):
    """Correlated TOI pairs from the earliest snapshot of each leg, with each leg's graded result."""
    res = {(str(r.game_date), str(r.nhl_game_id), str(r.nhl_id)): r.result
           for r in graded[graded["category"] == "toi"].itertuples()}
    if not res:
        return []
    ranks = None
    legs = []
    for (d, gid, pid, cat), (pk, _) in movement._earliest_picks().items():
        if cat != "toi" or (d, gid, pid) not in res:
            continue
        tr = pk.get("tier_rank")
        if not tr:
            ranks = ranks if ranks is not None else pairs.pregame_ranks()
            tr = ranks.get((gid, pid))
        legs.append({"game_date": d, "nhl_game_id": gid, "team": pk["team"], "player": pk["player"], "tier_rank": tr,
                     "side": pk["side"], "prob": float(pk["prob"]),
                     "x": {"hit": "h", "miss": "m", "push": "p"}.get(res[(d, gid, pid)], "v")})
    lifts = {kk: v for kk, v in (cfg.get("pair_lifts") or {}).items() if kk != "note"}
    rows = pairs.build_pairs(legs, lifts, k)
    if rows:
        hit = sum(r["x"] == "h" for r in rows)
        print(f"TOI PAIRS: {len(rows)} graded same-direction linked pairs, both hit {hit / len(rows):.1%} "
              f"(avg estimate {np.mean([r['est'] for r in rows]):.1%}; 2-pick 3x breakeven 33.3%)")
    return rows


def add_closing_results(moves, graded, k):
    """Second grading of the same picks: at the LAST line seen before puck drop, with the side the model
    takes at that line (same mean, repriced). The official record (everything else on the page) stays
    graded at the first line. Adds to each graded move row: a actual, x0 result at the first line,
    xc result at the closing line, oc / uc blind Over / Under at the closing line, pcc calibrated pc."""
    import grade
    res = {(str(r.game_date), str(r.nhl_game_id), str(r.nhl_id), r.category): r for r in graded.itertuples()}
    code = {"hit": "h", "miss": "m", "push": "p"}
    n = flips = 0
    for m in moves:
        r = res.get((m["d"], str(m["g"]), str(m["id"]), m["c"]))
        if r is None or r.result not in code or pd.isna(r.actual):
            continue
        a = float(r.actual)
        m.update(a=round(a, 2), x0=code[r.result], xc=code[grade.outcome(a, m["lc"], m["sc"])],
                 oc=code[grade.outcome(a, m["lc"], "over")], uc=code[grade.outcome(a, m["lc"], "under")],
                 pcc=round(0.5 + k * (m["pc"] - 0.5), 4))
        n += 1
        flips += m["sc"] != m["s"]
    if n:
        f = lambda key: sum(m.get(key) == "h" for m in moves) / max(1, sum(m.get(key) in ("h", "m") for m in moves))
        print(f"CLOSING LINE: {n} graded picks; model at first line {f('x0'):.1%}, at last line before puck drop "
              f"{f('xc'):.1%}; side changed on {flips}")


def build_underdog(cfg):
    """data/underdog/graded_results.csv -> docs/data/results_underdog.json. Same compact pick rows as
    PrizePicks plus t (line type of the picked side: standard / goblin / demon / unknown), mu (its
    payout multiplier) and sd (sides Underdog sold). No line-movement, pairs or LightGBM sections."""
    book = BOOKS["underdog"]
    out = path("docs", "data", book["results_json"])
    labels = {c: v["label"] for c, v in cfg["props"].items()}
    df = load_graded(book["graded"])
    k_used = (cfg.get("calibration") or {}).get("shrink", 1.0)
    base = {"generated_at": pd.Timestamp.now("UTC").isoformat(), "book": "underdog", "labels": labels,
            "moves": [], "pairs": [], "shadow": [], "calibration": {"k_used": k_used}}
    if df.empty:
        if os.path.isdir(book["snap_dir"]):   # only once Underdog has been priced at least once
            write_json(out, base | {"picks": [], "voids": 0, "excluded": 0})
            print("no graded Underdog picks yet; wrote an empty results_underdog.json")
        return
    df = classify(df, cfg)
    voids = int((df["result"] == "void").sum())
    df = df[df["result"] != "void"]
    df, n_ex = apply_exclusions(df)
    df["line_type"] = df["line_type"].fillna("unknown").replace("", "unknown")
    df["mult"] = pd.to_numeric(df["mult"], errors="coerce")
    code = {"hit": "h", "miss": "m", "push": "p"}
    picks = [{"d": r.game_date, "pl": r.player, "tm": r.team, "op": r.opp, "c": r.category,
              "l": r.line, "m": round(r.model_mean, 3), "s": r.side, "p": round(0.5 + k_used * (r.prob - 0.5), 4),
              "pr": round(r.prob, 4), "a": round(float(r.actual), 2), "x": code[r.result], "ox": code[r.blind_over],
              "ux": code[r.blind_under], "hd": 1 if r.headline else 0, "adj": 0, "v": r.model_version,
              "t": r.line_type, "mu": None if pd.isna(r.mult) else round(float(r.mult), 3),
              "sd": "" if pd.isna(r.sides) else str(r.sides),
              **tier_fields(r.game_date, r.nhl_game_id, r.nhl_id, r.category)}
             for r in df.itertuples()]
    write_json(out, base | {"picks": picks, "voids": voids, "excluded": n_ex})
    print(f"results_underdog.json: {len(picks)} graded picks ({voids} voids, {n_ex} excluded not shown)")
    for t, sub in df.groupby("line_type"):
        print_summary(f"UNDERDOG {t} / headline", sub[sub["headline"]])
        for cat, s2 in sub[~sub["headline"]].groupby("category"):
            print_summary(f"UNDERDOG {t} / experimental {cat}", s2)


def combo_rows(cfg, k_used):
    """data/graded_combos.csv -> compact pick rows for the page (experimental: hd 0) + a printed summary."""
    import grade
    if not os.path.exists(grade.COMBO_PATH):
        return [], 0
    df = pd.read_csv(grade.COMBO_PATH, dtype={"combo_key": str})
    for c in ("line", "model_mean", "prob", "actual"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    voids = int((df["result"] == "void").sum())
    df = df[df["result"] != "void"]
    df, _ = apply_exclusions(df)
    code = {"hit": "h", "miss": "m", "push": "p"}
    for cat, sub in df.groupby("category"):
        print_summary(f"COMBO {cat}", sub)
    return [{"d": r.game_date, "pl": r.player, "tm": r.team, "op": r.opp, "c": r.category, "l": r.line,
             "m": round(r.model_mean, 3), "s": r.side, "p": round(0.5 + k_used * (r.prob - 0.5), 4), "pr": round(r.prob, 4),
             "a": round(float(r.actual), 2), "x": code[r.result], "ox": code[r.blind_over], "ux": code[r.blind_under],
             "hd": 0, "adj": 0, "v": r.model_version, "cb": 1} for r in df.itertuples()], voids


def main():
    cfg = load_config()
    try:
        build_underdog(cfg)
    except Exception as e:   # a second book must never break the first
        print(f"Underdog results build failed (PrizePicks unaffected): {e!r}")
    df = load_graded()
    try:
        moves = movement.build_moves(cfg, exclusion_keys())
    except Exception as e:   # line movement is a bonus; never block the results page
        print(f"line-movement build failed: {e}")
        moves = []
    if df.empty:
        write_json(path("docs", "data", "results.json"),
                   {"generated_at": pd.Timestamp.now("UTC").isoformat(), "picks": [], "voids": 0, "excluded": 0,
                    "moves": moves, "labels": {c: v["label"] for c, v in cfg["props"].items()}})
        print("no graded picks yet; wrote an empty results.json")
        return 0
    df = classify(df, cfg)
    voids = int((df["result"] == "void").sum())
    df = df[df["result"] != "void"]
    df, n_ex = apply_exclusions(df)

    k_used = (cfg.get("calibration") or {}).get("shrink", 1.0)
    dec = df[df["result"].isin(["hit", "miss"]) & df["prob"].notna()]
    cal = {"k_used": k_used, "fitted_through": (cfg.get("calibration") or {}).get("fitted_through")}
    if len(dec) >= 100:
        k, lo, hi = model.fit_shrink(dec["prob"], dec["result"].eq("hit"))
        cal.update(k_fit=round(k, 3), k_lo=round(lo, 3), k_hi=round(hi, 3), n=int(len(dec)))
        print(f"CALIBRATION: using shrink {k_used}; best fit on {len(dec)} graded picks = {k:.2f} (95% {lo:.2f}-{hi:.2f})"
              + ("  <- consider updating config.json" if not lo <= k_used <= hi else ""))

    code = {"hit": "h", "miss": "m", "push": "p"}
    try:
        shadow_rows = build_shadow(df, k_used)
    except Exception as e:   # the comparison is a bonus; never block the results page
        print(f"shadow comparison failed: {e}")
        shadow_rows = []
    challengers = {}
    for key, ch in (cfg.get("challengers") or {}).items():
        try:
            challengers[key] = {"label": ch.get("label", key), "rows": build_shadow(df, k_used, key, ch.get("label", key)),
                                "backtest": backtest_rows(df, k_used, path("data", "backtest", f"{key}.csv")),
                                "note": ch.get("note", "")}
        except Exception as e:
            print(f"challenger {key} results failed: {e!r}")
    try:
        add_closing_results(moves, df, k_used)
    except Exception as e:   # bonus section; never block the results page
        print(f"closing-line grading failed: {e!r}")
    try:
        pair_rows = build_graded_pairs(cfg, df, k_used)
    except Exception as e:   # pairs are a bonus; never block the results page
        print(f"pairs build failed: {e}")
        pair_rows = []
    try:
        cpicks, cvoids = combo_rows(cfg, k_used)
    except Exception as e:   # combos are a bonus; never block the results page
        print(f"combo results failed: {e!r}")
        cpicks, cvoids = [], 0
    picks = [{"d": r.game_date, "pl": r.player, "tm": r.team, "op": r.opp, "c": r.category,
              "l": r.line, "m": round(r.model_mean, 3), "s": r.side, "p": round(0.5 + k_used * (r.prob - 0.5), 4), "pr": round(r.prob, 4),
              "a": round(float(r.actual), 2), "x": code[r.result], "ox": code[r.blind_over], "ux": code[r.blind_under],
              "hd": 1 if r.headline else 0, "adj": 1 if str(r.adjusted_odds).lower() == "true" else 0,
              "v": r.model_version, **tier_fields(r.game_date, r.nhl_game_id, r.nhl_id, r.category)}
             for r in df.itertuples()] + cpicks
    for m in moves:   # line-movement / closing-line rows get the same tier label
        m["tr"] = tier_for(m["d"], m.get("g"), m.get("id"), m["c"])
    voids += cvoids
    write_json(path("docs", "data", "results.json"),
               {"generated_at": pd.Timestamp.now("UTC").isoformat(), "voids": voids, "excluded": n_ex,
                "labels": {c: v["label"] for c, v in cfg["props"].items()}, "picks": picks,
                "moves": moves, "calibration": cal, "pairs": pair_rows,
                "shadow": shadow_rows, "challengers": challengers})
    print(f"results.json: {len(picks)} graded picks ({voids} voids, {n_ex} excluded not shown)")
    print("LINE MOVEMENT headline: " + movement.summarize([m for m in moves if m["hd"]]))
    print("LINE MOVEMENT experimental: " + movement.summarize([m for m in moves if not m["hd"]]))
    print_summary("HEADLINE", df[df["headline"]])
    for cat, sub in df[~df["headline"]].groupby("category"):
        print_summary(f"EXPERIMENTAL {cat}", sub)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
