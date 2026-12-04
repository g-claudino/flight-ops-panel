#!/usr/bin/env python3
"""Forecast vs observed icing: score icing advisories (G-AIRMET, SIGMETs)
and the simple model rule against pilot reports (PIREPs).

    python verify_icing.py 2026-12-04                 # one day (computes it)
    python verify_icing.py 2026-12-01 2026-12-04      # sum of already-verified days

Scores (Brown et al. 1997): PODy = share of icing reports inside the
forecast area; PODy MOD+ = same for moderate-or-greater; PODn = share of
"no icing" reports outside it; TSS = PODy + PODn - 1. Area/volume % show
how much airspace the product covered: a product covering everything would
score PODy = 1, so read PODy together with volume %.
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys

import pandas as pd

from icing_analysis.verification import COUNT_COLUMNS, VERIFY_DIR, scores, verify_day


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("start", help="UTC date YYYY-MM-DD")
    parser.add_argument("end", nargs="?", help="last UTC date (inclusive) to sum over already-verified days")
    parser.add_argument("--no-model", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    start = dt.date.fromisoformat(args.start)
    if args.end is None:
        _, summary = verify_day(start, use_model=not args.no_model)
    else:
        end = dt.date.fromisoformat(args.end)
        files = [VERIFY_DIR / f"icing_verification_{(start + dt.timedelta(days=i)).isoformat()}.csv"
                 for i in range((end - start).days + 1)]
        frames = [pd.read_csv(f) for f in files if f.exists()]
        if not frames:
            print("No verified days in that range; run verify_icing.py DATE (or build_day.py) first.")
            sys.exit(1)
        summary = pd.concat(frames)

    if summary.empty:
        print("No PIREPs with a usable position and level.")
        return
    agg = summary.groupby("product", sort=False).agg(
        **{c: (c, "sum") for c in COUNT_COLUMNS}, area_pct=("area_pct", "mean"), volume_pct=("volume_pct", "mean"),
        days=("date", "nunique"),
    ).reset_index()
    table = scores(agg)
    cols = ["product", "days", "n_yes", "PODy", "n_mod", "PODy_mod", "n_no", "PODn", "TSS", "POFD_mog", "PSS_mog",
            "area_pct", "volume_pct"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print("\n" + table[cols].to_string(index=False))
    print("\nPODy: icing reports inside the product | PODn: no-icing reports outside it | "
          "TSS = PODy + PODn - 1 | area/volume %: share of the US domain covered (time-averaged).\n"
          "POFD_mog / PSS_mog: NOAA GSD-50 scoring for moderate-or-greater (MOG) forecasts: false alarm = lighter or "
          "no-icing report inside; PSS = PODy_mod - POFD_mog.")


if __name__ == "__main__":
    sys.exit(main())
