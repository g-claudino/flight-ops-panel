#!/usr/bin/env python3
"""Compress finished days of raw OpenSky snapshots, losslessly.

main.py writes one file per poll (data/raw/DAY/snapshot_HHMMSS.parquet).
This merges a finished day into a single data/raw/DAY.parquet, about 3.5x
smaller, and deletes the per-poll files once the packed file has been read
back and checked. Every script reads both forms, so a day can be rebuilt
(build_day.py) before or after packing.

    python pack_raw.py                # every finished day (before today, UTC)
    python pack_raw.py 2026-12-04     # one day
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys

from aircraft_tracker.config import RAW_DIR
from aircraft_tracker.raw_store import pack_day

log = logging.getLogger("pack_raw")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("days", nargs="*", help="UTC dates YYYY-MM-DD (default: every finished day)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    days = args.days or sorted(p.name for p in RAW_DIR.iterdir() if p.is_dir() and p.name < today)
    if today in days:
        log.error("%s is still being collected; pack it tomorrow", today)
        sys.exit(1)
    failed = 0
    for day in days:
        try:
            if pack_day(day) is None:
                log.info("%s: nothing to pack", day)
        except Exception:  # keep the per-poll files and go on with the next day
            log.exception("Packing %s failed; its per-poll files were kept", day)
            failed += 1
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
