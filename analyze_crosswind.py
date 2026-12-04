#!/usr/bin/env python3
"""Match a day's takeoffs and landings with METARs and flag strong crosswinds.

Needs data/takeoffs/takeoffs_DATE.csv and data/landings/landings_DATE.csv
(written live by main.py, or built from raw snapshots with extract_events.py).

Usage:
    python analyze_crosswind.py 2026-12-03
    python analyze_crosswind.py 2026-12-03 --threshold 15 --min-confidence high
    python analyze_crosswind.py 2026-12-03 --kind landing
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys

import pandas as pd

from crosswind_analysis.airports import load_reference
from crosswind_analysis.pipeline import run

CONFIDENCE_ORDER = ["low", "medium", "high"]


def report(df: pd.DataFrame, kind: str, threshold: float, min_confidence: str) -> None:
    title = f"{kind.capitalize()}s"
    if df.empty:
        print(f"\n=== {title}: none could be matched to an airport ===")
        return

    allowed = CONFIDENCE_ORDER[CONFIDENCE_ORDER.index(min_confidence):]
    with_wind = df[df["crosswind_kt"].notna()]
    usable = with_wind[with_wind["runway_confidence"].isin(allowed)]

    print(f"\n=== {title} ===")
    print(f"Matched to an airport:          {len(df)}")
    print(f"  with runway + METAR:          {len(with_wind)}")
    print(f"  ...runway confidence >= {min_confidence}: {len(usable)}")
    print(f"  no METAR found:               {df['metar_time'].isna().sum()}")
    print(f"\nRunway confidence:\n{df['runway_confidence'].value_counts(dropna=False).to_string()}")
    if usable.empty:
        return

    print(f"\nCrosswind categories (confidence >= {min_confidence}):")
    print(usable["crosswind_category"].value_counts().to_string())

    flagged = usable[usable["crosswind_kt"] >= threshold].sort_values("crosswind_kt", ascending=False)
    print(f"\nStrong-crosswind {kind}s (>= {threshold:g} kt): {len(flagged)} of {len(usable)}")
    if not flagged.empty:
        cols = [
            "est_time_utc", "callsign", "airport_ident", "runway", "runway_confidence",
            "wdir", "wspd", "wgst", "crosswind_kt", "crosswind_from", "gust_crosswind_kt", "headwind_kt",
        ]
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print(flagged[cols].head(25).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("date", help="UTC date, YYYY-MM-DD")
    parser.add_argument("--kind", choices=["takeoff", "landing", "both"], default="both")
    parser.add_argument("--threshold", type=float, default=10.0, help="crosswind (kt) counted as strong")
    parser.add_argument(
        "--min-confidence", choices=CONFIDENCE_ORDER, default="medium",
        help="minimum runway-identification confidence included in the summary (all rows are still saved)",
    )
    parser.add_argument("--metar-tolerance", type=int, default=90, help="max METAR age in minutes")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    day = dt.date.fromisoformat(args.date)
    kinds = ["takeoff", "landing"] if args.kind == "both" else [args.kind]
    ref = load_reference()
    for kind in kinds:
        try:
            df = run(day, args.threshold, args.metar_tolerance, kind=kind, ref=ref)
        except FileNotFoundError as exc:
            print(exc)
            continue
        report(df, kind, args.threshold, args.min_confidence)


if __name__ == "__main__":
    sys.exit(main())
