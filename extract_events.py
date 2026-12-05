#!/usr/bin/env python3
"""Replay a day's raw OpenSky snapshots through the tracker to rebuild
that day's takeoff and landing lists (overwriting them), e.g. for data
collected before detection existed or after the detection rules change.
Only as good as the raw data: with --raw-every > 1 in main.py, snapshots
are missing.

Usage:
    python extract_events.py 2026-12-03
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys

import pandas as pd

from aircraft_tracker.config import RAW_DIR
from aircraft_tracker.raw_store import has_day, iter_snapshots, load_day
from aircraft_tracker.storage import write_events_day, write_flights_day
from aircraft_tracker.tracker import FlightTracker

log = logging.getLogger("extract_events")

# Snapshots around midnight are replayed too: the end of the previous day
# gives a takeoff just after midnight its preceding on-ground sample, and
# the start of the next day lets late flights land or go stale normally.
PREVIOUS_DAY_FROM_HHMMSS = "233000"
NEXT_DAY_UNTIL_HHMMSS = "003000"


def _snapshots(day: dt.date) -> pd.DataFrame:
    """The day's snapshots plus the neighbouring half hours (packed or not)."""
    frames = [
        load_day(day - dt.timedelta(days=1), start_hhmmss=PREVIOUS_DAY_FROM_HHMMSS),
        load_day(day),
        load_day(day + dt.timedelta(days=1), end_hhmmss=NEXT_DAY_UNTIL_HHMMSS),
    ]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def extract(day: dt.date, gap_minutes: int = 15) -> dict:
    """Rebuild the day's takeoff, landing and flight files; returns {"takeoff": n, "landing": n}."""
    if not has_day(day):
        raise FileNotFoundError(f"No raw snapshots found for {day} under {RAW_DIR}")

    tracker = FlightTracker(gap_seconds=gap_minutes * 60)
    events, flights = [], []
    n_snapshots = 0
    for snapshot_time, states in iter_snapshots(_snapshots(day)):
        n_snapshots += 1
        events.extend(tracker.process_snapshot(states, snapshot_time))
        finished, landings = tracker.sweep_stale(snapshot_time)
        events.extend(landings)
        flights.extend(finished)
    finished, landings = tracker.sweep_stale(float("inf"))  # close whatever is left
    events.extend(landings)
    flights.extend(finished)

    events = [e for e in events if e.date() == day.isoformat()]
    paths = write_events_day(day.isoformat(), events)
    flights_path = write_flights_day(day.isoformat(), flights)
    counts = pd.Series([f"{e.kind}/{e.detection}" for e in events]).value_counts().to_dict()
    log.info("Replayed %d snapshot(s): %s -> %s, %s", n_snapshots, counts,
             ", ".join(map(str, paths.values())), flights_path)
    return {kind: sum(e.kind == kind for e in events) for kind in paths}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("date", help="UTC date, YYYY-MM-DD")
    parser.add_argument("--gap-minutes", type=int, default=15)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        extract(dt.date.fromisoformat(args.date), args.gap_minutes)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    sys.exit(main())
