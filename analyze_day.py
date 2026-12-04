#!/usr/bin/env python3
"""Quick-look analysis of one day's tracked flights.

Usage:
    python analyze_day.py 2026-09-27
"""
from __future__ import annotations

import sys

import pandas as pd

from aircraft_tracker.config import FLIGHTS_DIR


def main(day: str) -> None:
    path = FLIGHTS_DIR / f"flights_{day}.csv"
    if not path.exists():
        print(f"No data file at {path}. Has the tracker run for {day} yet?")
        sys.exit(1)

    df = pd.read_csv(path)
    print(f"Loaded {len(df)} flight records from {path}\n")

    print("Flights by origin country (top 10):")
    print(df["origin_country"].value_counts().head(10), "\n")

    print("Duration (minutes) summary:")
    print((df["duration_s"] / 60).describe(), "\n")

    print("Max altitude (m) summary:")
    print(df["max_altitude_m"].describe())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
