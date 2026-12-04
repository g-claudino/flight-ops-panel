#!/usr/bin/env python3
"""Poll NOAA's Aviation Weather Data API for METARs at chosen stations.

Examples:
    # One-off pull of the last 2 hours for a few airports
    python fetch_metar.py --stations KJFK,LFPG,EGLL --once

    # Continuous polling every 30 minutes (METARs are issued ~hourly)
    python fetch_metar.py --stations KJFK,LFPG,EGLL --interval 1800

    # Backfill as much history as the API allows (up to 15 days back)
    python fetch_metar.py --stations KJFK --hours 360 --once
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

from metar_tracker.metar_client import MetarClient
from metar_tracker.storage import append_metars

log = logging.getLogger("metar_tracker")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stations", required=True, help="comma-separated ICAO station ids, e.g. KJFK,LFPG")
    parser.add_argument("--hours", type=float, default=2.0, help="lookback window per request (max ~360 = 15 days)")
    parser.add_argument("--interval", type=int, default=1800, help="seconds between polls (default 1800)")
    parser.add_argument("--once", action="store_true", help="poll a single time and exit")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    stations = [s.strip().upper() for s in args.stations.split(",") if s.strip()]
    client = MetarClient()

    while True:
        records = client.get_metars(stations, hours=args.hours)
        append_metars(records)

        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
