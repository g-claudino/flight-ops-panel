"""Writes scraped BEA events to a CSV, deduplicated by detail_url."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ACCIDENTS_DIR = PROJECT_ROOT / "data" / "accidents"

log = logging.getLogger(__name__)


def append_events(records: list[dict], year_from: int, year_to: int) -> None:
    if not records:
        return

    ACCIDENTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ACCIDENTS_DIR / f"bea_events_{year_from}_{year_to}.csv"

    df = pd.DataFrame(records)
    if out_path.exists():
        existing = pd.read_csv(out_path)
        combined = pd.concat([existing, df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["detail_url"], keep="last")
    else:
        combined = df

    combined.to_csv(out_path, index=False)
    log.info("Wrote %d event(s) to %s", len(combined), out_path)
