#!/usr/bin/env python3
"""Match a day's flight trajectories against icing evidence:

  area    - inside an icing SIGMET (worldwide) or US AIRMET/G-AIRMET,
            within its altitude band and validity time
  report  - near a pilot report of icing (PIREP/AIREP) in time, space and level
  model   - in supercooled, near-saturated air per Open-Meteo (a potential,
            not an observation)

Needs raw snapshots (data/raw/DATE, written by main.py). NOAA keeps reports
for ~15 days; run this within that window (the data is then cached in
data/icing_wx/).

Usage:
    python analyze_icing.py 2026-12-04
    python analyze_icing.py 2026-12-04 --no-model
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys

import pandas as pd

from icing_analysis.pipeline import ICING_DIR, PIREP_RADIUS_KM, run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("date", help="UTC date, YYYY-MM-DD")
    parser.add_argument("--no-model", action="store_true", help="skip Open-Meteo icing potential")
    parser.add_argument("--model-max-locations", type=int, default=1000,
                        help="cap on 0.5-degree grid cells fetched from Open-Meteo (default 1000)")
    parser.add_argument("--step", type=int, default=120,
                        help="interpolate positions every N seconds between polls (0 = off, default 120)")
    parser.add_argument("--gap-minutes", type=int, default=15)
    parser.add_argument("--pirep-radius-km", type=float, default=PIREP_RADIUS_KM)
    parser.add_argument("--refresh", action="store_true", help="re-download reports even if cached")
    parser.add_argument("--top", type=int, default=15, help="flights to print")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    day = dt.date.fromisoformat(args.date)
    exposures, summary, stats = run(
        day,
        use_model=not args.no_model,
        model_max_locations=args.model_max_locations,
        step_s=args.step,
        gap_minutes=args.gap_minutes,
        pirep_radius_km=args.pirep_radius_km,
        refresh=args.refresh,
    )

    print(f"\n=== Icing exposure, {day} ===")
    print(f"Flights analysed:          {stats['flights']}")
    print(f"Icing advisory areas:      {stats['advisories']} (skipped, no usable polygon: {stats['advisories_skipped']})")
    print(f"Icing pilot reports:       {stats['icing_pireps']}")
    print(f"Flights with any evidence: {len(summary)}")
    if exposures.empty:
        return
    print("\nFlights per evidence source:")
    print(exposures.groupby("source")["flight_id"].nunique().to_string())

    pd.set_option("display.width", 200)
    cols = ["callsign", "icao24", "first_exposure_utc", "sources", "max_severity_rank",
            "n_advisory_areas", "n_icing_pireps_nearby", "possible_pirep_reporter",
            "model_minutes_in_icing", "min_alt_ft", "max_alt_ft"]
    print(f"\nTop {args.top} flights (severity rank: 1 trace .. 4 moderate .. 6 severe, 0 = model only):")
    print(summary[cols].head(args.top).to_string(index=False))
    print(f"\nDetails: {ICING_DIR}/icing_exposures_{day}.csv and icing_flights_{day}.csv")


if __name__ == "__main__":
    sys.exit(main())
