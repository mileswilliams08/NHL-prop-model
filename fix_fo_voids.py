"""
One-time repair (Dec 2026): the faceoff download (fo_backfill.py) failed in the daily run from Nov 19, and
grade.py voided every faceoffs pick whose game had no faceoff counts yet. This removes those voided rows
from both graded logs so the next grading run grades them again (grade.py now waits for the faceoff data
instead of voiding). A player who really didn't play is voided again on regrade.

    python fix_fo_voids.py            # show what would be removed
    python fix_fo_voids.py --apply    # remove them
"""
import argparse
import os

import pandas as pd

from common import BOOKS

ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
ap.add_argument("--since", default="2026-11-19")
a = ap.parse_args()
for book in BOOKS.values():
    path = book["graded"]
    if not os.path.exists(path):
        continue
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    bad = (df["category"] == "faceoffs") & (df["result"] == "void") & (df["game_date"] >= a.since)
    print(f"{book['label']}: {bad.sum()} voided faceoffs picks since {a.since} "
          f"({df.loc[bad, 'game_date'].min() if bad.any() else '-'} .. {df.loc[bad, 'game_date'].max() if bad.any() else '-'})")
    if a.apply and bad.any():
        df[~bad].to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        print(f"  removed; they'll be regraded on the next grade.py run")
if not a.apply:
    print("\nNothing changed. Run with --apply to remove them.")
