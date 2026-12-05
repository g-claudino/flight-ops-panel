"""Writes raw snapshots and daily flight summaries to disk."""
from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import pandas as pd

from .config import FLIGHTS_DIR, LANDINGS_DIR, RAW_DIR, TAKEOFFS_DIR
from .tracker import FlightRecord, RunwayEvent

log = logging.getLogger(__name__)


def append_raw_snapshot(states: list[dict], snapshot_time: float) -> None:
    if not states:
        return
    day = dt.datetime.fromtimestamp(snapshot_time, tz=dt.timezone.utc).date().isoformat()
    day_dir = RAW_DIR / day
    day_dir.mkdir(parents=True, exist_ok=True)

    hhmmss = dt.datetime.fromtimestamp(snapshot_time, tz=dt.timezone.utc).strftime("%H%M%S")
    out_path = day_dir / f"snapshot_{hhmmss}.parquet"

    df = pd.DataFrame(states)
    df["snapshot_time"] = snapshot_time
    df.to_parquet(out_path, index=False)
    log.info("Wrote raw snapshot: %s (%d aircraft)", out_path, len(df))


def append_flights(records: list[FlightRecord]) -> None:
    if not records:
        return

    FLIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    by_date: dict[str, list[dict]] = {}
    for record in records:
        by_date.setdefault(record.date(), []).append(record.as_row())

    for day, rows in by_date.items():
        out_path = FLIGHTS_DIR / f"flights_{day}.csv"
        df = pd.DataFrame(rows)
        header = not out_path.exists()
        df.to_csv(out_path, mode="a", header=header, index=False)
        log.info("Appended %d flight(s) to %s", len(df), out_path)


def write_flights_day(day: str, records: list[FlightRecord]) -> Path:
    """Overwrite one day's flight file (used when rebuilding from raw, which
    also merges flights that a tracker restart split in two)."""
    FLIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    path = FLIGHTS_DIR / f"flights_{day}.csv"
    pd.DataFrame([r.as_row() for r in records if r.date() == day]).to_csv(path, index=False)
    return path


EVENT_DIRS = {"takeoff": TAKEOFFS_DIR, "landing": LANDINGS_DIR}


def events_path(kind: str, day: str) -> Path:
    """data/takeoffs/takeoffs_DAY.csv or data/landings/landings_DAY.csv"""
    return EVENT_DIRS[kind] / f"{kind}s_{day}.csv"


def write_events_day(day: str, events: list[RunwayEvent]) -> dict[str, Path]:
    """Overwrite one day's takeoff and landing files (used when rebuilding from raw)."""
    paths = {}
    for kind in EVENT_DIRS:
        path = events_path(kind, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([e.as_row() for e in events if e.kind == kind]).to_csv(path, index=False)
        paths[kind] = path
    return paths


def append_events(events: list[RunwayEvent]) -> None:
    """Merge takeoff/landing events into the daily CSVs, deduplicated so
    that replaying the same raw snapshots twice doesn't double-count."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for event in events:
        groups.setdefault((event.kind, event.date()), []).append(event.as_row())

    for (kind, day), rows in groups.items():
        out_path = events_path(kind, day)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        if out_path.exists() and out_path.stat().st_size > 1:
            df = pd.concat([pd.read_csv(out_path), df], ignore_index=True)
            df = df.drop_duplicates(subset=["icao24", "air_time_utc"], keep="last")
        df.to_csv(out_path, index=False)
        log.info("%s file %s now has %d row(s)", kind.capitalize(), out_path, len(df))
