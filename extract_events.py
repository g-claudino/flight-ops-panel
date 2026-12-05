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
from aircraft_tracker.storage import write_events_day, write_flights_day
from aircraft_tracker.tracker import FlightTracker

log = logging.getLogger("extract_events")

# Snapshots around midnight are replayed too: the end of the previous day
# gives a takeoff just after midnight its preceding on-ground sample, and
# the start of the next day lets late flights land or go stale normally.
PREVIOUS_DAY_FROM_HHMMSS = "233000"
NEXT_DAY_UNTIL_HHMMSS = "003000"


def _snapshot_time(path, df: pd.DataFrame) -> float:
    if "snapshot_time" in df.columns and len(df):
        return float(df["snapshot_time"].iloc[0])
    day = path.parent.name
    hhmmss = path.stem.removeprefix("snapshot_")
    stamp = dt.datetime.strptime(f"{day} {hhmmss}", "%Y-%m-%d %H%M%S")
    return stamp.replace(tzinfo=dt.timezone.utc).timestamp()


def _snapshot_files(day: dt.date) -> list:
    def stamps(d: dt.date):
        return sorted((RAW_DIR / d.isoformat()).glob("snapshot_*.parquet"))

    prev = [p for p in stamps(day - dt.timedelta(days=1)) if p.stem.removeprefix("snapshot_") >= PREVIOUS_DAY_FROM_HHMMSS]
    nxt = [p for p in stamps(day + dt.timedelta(days=1)) if p.stem.removeprefix("snapshot_") <= NEXT_DAY_UNTIL_HHMMSS]
    return prev + stamps(day) + nxt


def extract(day: dt.date, gap_minutes: int = 15) -> dict:
    """Rebuild the day's takeoff, landing and flight files; returns {"takeoff": n, "landing": n}."""
    files = _snapshot_files(day)
    if not any(p.parent.name == day.isoformat() for p in files):
        raise FileNotFoundError(f"No raw snapshots found under {RAW_DIR / day.isoformat()}")

    tracker = FlightTracker(gap_seconds=gap_minutes * 60)
    events, flights = [], []
    for path in files:
        df = pd.read_parquet(path)
        snapshot_time = _snapshot_time(path, df)
        states = df.astype(object).where(df.notna(), None).to_dict("records")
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
    log.info("Replayed %d snapshot(s): %s -> %s, %s", len(files), counts,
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
