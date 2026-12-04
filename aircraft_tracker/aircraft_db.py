"""Aircraft metadata (registration, manufacturer, model, type, operator)
by ICAO24 address, from the OpenSky Network aircraft database:
https://opensky-network.org/datasets/metadata/

The ~110 MB CSV is downloaded once and reduced to
data/reference/aircraft_db.parquet (refreshed after 90 days).
Manufacturer names are normalized through ICAO Doc 8643 type designators
so that e.g. "Airbus", "AIRBUS SAS" and "Airbus Industrie" become one.
"""
from __future__ import annotations

import datetime as dt
import logging
import re

import pandas as pd
import requests

from .config import REFERENCE_DIR

S3_BUCKET = "https://s3.opensky-network.org/data-samples"
FALLBACK_KEY = "metadata/aircraft-database-complete-2025-08.csv"
DOC8643_URL = f"{S3_BUCKET}/metadata/doc8643AircraftTypes.csv"
DB_PATH = REFERENCE_DIR / "aircraft_db.parquet"
MAX_AGE = dt.timedelta(days=90)
KEEP = {
    "icao24": "icao24",
    "registration": "registration",
    "manufacturerIcao": "manufacturer_icao",
    "manufacturerName": "manufacturer_name",
    "model": "model",
    "typecode": "typecode",
    "operator": "operator",
    "operatorIcao": "operator_icao",
    "icaoAircraftClass": "aircraft_class",
    "built": "built",
}

log = logging.getLogger(__name__)


def _latest_key() -> str:
    """Newest aircraft-database-complete-YYYY-MM.csv in the public bucket."""
    try:
        resp = requests.get(
            S3_BUCKET, params={"list-type": "2", "prefix": "metadata/aircraft-database-complete-"}, timeout=30
        )
        resp.raise_for_status()
        keys = re.findall(r"<Key>(metadata/aircraft-database-complete-\d{4}-\d{2}\.csv)</Key>", resp.text)
        return max(keys) if keys else FALLBACK_KEY
    except requests.RequestException:
        return FALLBACK_KEY


def _clean(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.mask(s.isin(["", "unknow", "unknown", "nan"]))


def _build() -> pd.DataFrame:
    key = _latest_key()
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = REFERENCE_DIR / "aircraft_db_download.csv"
    log.info("Downloading %s/%s (~110 MB, once)", S3_BUCKET, key)
    with requests.get(f"{S3_BUCKET}/{key}", stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(1 << 20):
                f.write(chunk)

    # Newer files quote with ' ; older ones with " .
    with open(tmp, encoding="utf-8", errors="replace") as f:
        quote = "'" if f.readline().startswith("'") else '"'
    df = pd.read_csv(tmp, quotechar=quote, usecols=list(KEEP), dtype=str, keep_default_na=False,
                     on_bad_lines="skip", encoding_errors="replace")
    tmp.unlink()
    df = df.rename(columns=KEEP)
    for col in df.columns:
        df[col] = _clean(df[col])
    df["icao24"] = df["icao24"].str.lower()
    df = df[df["icao24"].str.fullmatch(r"[0-9a-f]{6}", na=False)].drop_duplicates("icao24", keep="last")

    doc = pd.read_csv(DOC8643_URL, dtype=str)
    by_type = doc.groupby("Designator")["ManufacturerCode"].agg(lambda s: s.mode().iat[0])
    df["manufacturer"] = (
        df["typecode"].map(by_type)
        .fillna(df["manufacturer_icao"])
        .fillna(df["manufacturer_name"].str.upper())
        .str.title()
        .str.replace(r"'S\b", "'s", regex=True)  # title() gives "Van'S"
    )
    df = df.drop(columns=["manufacturer_icao", "manufacturer_name"])
    df.to_parquet(DB_PATH, index=False)
    log.info("Aircraft database: %d aircraft -> %s", len(df), DB_PATH)
    return df


def load_aircraft_db(refresh: bool = False) -> pd.DataFrame:
    stale = not DB_PATH.exists() or (
        dt.datetime.now() - dt.datetime.fromtimestamp(DB_PATH.stat().st_mtime) > MAX_AGE
    )
    if refresh or stale:
        try:
            return _build()
        except requests.RequestException as exc:
            if not DB_PATH.exists():
                raise
            log.warning("Could not refresh aircraft database (%s); using the cached copy", exc)
    df = pd.read_parquet(DB_PATH)
    df["manufacturer"] = df["manufacturer"].str.replace(r"'S\b", "'s", regex=True)
    return df
