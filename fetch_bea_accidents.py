#!/usr/bin/env python3
"""Scrape BEA's public "notified events" database for a year range.

BEA has no official API for this data (see accidents_tracker/bea_client.py
for details on how this works and its limitations).

Examples:
    # All notified events in 2024 and 2025
    python fetch_bea_accidents.py --year-from 2024 --year-to 2025

    # Filter by registration or location text, and cap to 3 pages (testing)
    python fetch_bea_accidents.py --year-from 2026 --year-to 2026 --subject F-GX --max-pages 3
"""
from __future__ import annotations

import argparse
import logging
import sys

from accidents_tracker.bea_client import BEAClient
from accidents_tracker.storage import append_events

log = logging.getLogger("accidents_tracker")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--year-from", type=int, required=True)
    parser.add_argument("--year-to", type=int, required=True)
    parser.add_argument("--subject", type=str, default=None, help="free-text filter (registration/location)")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds to wait between page requests")
    parser.add_argument("--max-pages", type=int, default=None, help="stop after this many pages (default: all)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    client = BEAClient(delay=args.delay)
    events = list(client.fetch_events(
        args.year_from, args.year_to, subject=args.subject, max_pages=args.max_pages,
    ))
    append_events(events, args.year_from, args.year_to)
    log.info("Done: %d event(s) total", len(events))


if __name__ == "__main__":
    sys.exit(main())
