"""Writes fetched METAR records to daily CSV files, deduplicated by
(station, observation time)."""
from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METAR_DIR = PROJECT_ROOT / "data" / "metar"

log = logging.getLogger(__name__)

COLUMNS = [
    "icaoId", "obsTime", "reportTime", "temp", "dewp", "wdir", "wspd", "wgst",
    "visib", "altim", "slp", "wxString", "metarType", "lat", "lon", "elev", "rawOb",
]


def append_metars(records: list[dict]) -> None:
    if not records:
        return

    METAR_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df = df[[c for c in COLUMNS if c in df.columns]]
    df["obs_date"] = df["obsTime"].apply(
        lambda t: dt.datetime.fromtimestamp(t, tz=dt.timezone.utc).date().isoformat()
    )

    for day, day_df in df.groupby("obs_date"):
        out_path = METAR_DIR / f"metar_{day}.csv"
        day_df = day_df.drop(columns="obs_date")

        if out_path.exists():
            existing = pd.read_csv(out_path)
            combined = pd.concat([existing, day_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["icaoId", "obsTime"], keep="last")
        else:
            combined = day_df

        combined.to_csv(out_path, index=False)
        log.info("Wrote %d METAR record(s) to %s", len(combined), out_path)
