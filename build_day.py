#!/usr/bin/env python3
"""Run every analysis step for one UTC day, so the panel has data for it:

  1. rebuild takeoffs + landings from raw snapshots (extract_events.py)
  2. crosswind at takeoff and landing (analyze_crosswind.py)
  3. icing exposure along trajectories (analyze_icing.py)
  4. forecast vs observed icing: advisories scored against PIREPs (verify_icing.py)

Run it for each finished day, within 15 days (NOAA's METAR/PIREP
retention), e.g. from cron shortly after midnight UTC:

    python build_day.py 2026-12-04
    python build_day.py yesterday
    python build_day.py 2026-12-04 --no-model   # skip the model icing potential

The model icing potential uses the global GFS grids when they exist for the
day (python icing_brazil.py update DAY, run first by ops/nightly.sh) and
Open-Meteo otherwise.
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys

from aircraft_tracker.raw_store import has_day
from crosswind_analysis.airports import load_reference
from crosswind_analysis.pipeline import run as run_crosswind
from extract_events import extract
from icing_analysis.pipeline import run as run_icing
from icing_analysis.verification import verify_day

log = logging.getLogger("build_day")


def parse_day(value: str) -> dt.date:
    today = dt.datetime.now(dt.timezone.utc).date()
    if value == "today":
        return today
    if value == "yesterday":
        return today - dt.timedelta(days=1)
    return dt.date.fromisoformat(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("date", help="UTC date YYYY-MM-DD, 'today' or 'yesterday'")
    parser.add_argument("--no-icing", action="store_true")
    parser.add_argument("--no-model", action="store_true", help="icing without the model (GFS / Open-Meteo)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    day = parse_day(args.date)
    has_raw = has_day(day)
    if has_raw:
        extract(day)
    else:
        log.warning("No raw snapshots for %s: using the takeoffs/landings main.py logged live, skipping icing", day)

    ref = load_reference()
    for kind in ("takeoff", "landing"):
        try:
            df = run_crosswind(day, kind=kind, ref=ref)
            log.info("Crosswind: %d %s(s) matched to an airport", len(df), kind)
        except FileNotFoundError as exc:
            log.warning("%s", exc)

    if has_raw and not args.no_icing:
        _, summary, _ = run_icing(day, use_model=not args.no_model)
        log.info("Icing: %d flight(s) with evidence", len(summary))
    if not args.no_icing:
        verify_day(day, use_model=not args.no_model)
    log.info("Done. Open the panel with: streamlit run dashboard.py")


if __name__ == "__main__":
    sys.exit(main())
