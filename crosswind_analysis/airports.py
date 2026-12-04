"""Airport + runway reference data from OurAirports (public domain,
https://ourairports.com/data/), and lookups from a takeoff position/track
to the airport and runway it most likely used."""
from __future__ import annotations

import datetime as dt
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_DIR = PROJECT_ROOT / "data" / "reference"

AIRPORTS_URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"
COUNTRIES_URL = "https://davidmegginson.github.io/ourairports-data/countries.csv"
RUNWAYS_URL = "https://davidmegginson.github.io/ourairports-data/runways.csv"
CACHE_MAX_AGE = dt.timedelta(days=30)

AIRPORT_TYPES = {"large_airport", "medium_airport", "small_airport"}
ICAO_RE = re.compile(r"^[A-Z]{4}$")
RUNWAY_NUMBER_RE = re.compile(r"^(\d{1,2})")
EARTH_RADIUS_KM = 6371.0

log = logging.getLogger(__name__)


def _cached_csv(url: str, filename: str) -> pd.DataFrame:
    path = REFERENCE_DIR / filename
    stale = not path.exists() or (
        dt.datetime.now() - dt.datetime.fromtimestamp(path.stat().st_mtime) > CACHE_MAX_AGE
    )
    if stale:
        log.info("Downloading %s", url)
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
    # keep_default_na=False: "NA" is a real value here (continent = North America).
    return pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)


def _bearing_deg(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return np.degrees(np.arctan2(x, y)) % 360


def _ident_heading(idents: pd.Series) -> pd.Series:
    """Runway number x10, e.g. "09L" -> 90. This is a *magnetic* heading,
    so only a rough fallback when no true heading or coordinates exist."""
    numbers = idents.astype(str).str.extract(RUNWAY_NUMBER_RE, expand=False).astype(float)
    return (numbers * 10) % 360


def _runway_ends(runways: pd.DataFrame) -> pd.DataFrame:
    rw = runways[runways["closed"] != 1].copy()
    coord_bearing = _bearing_deg(
        rw["le_latitude_deg"], rw["le_longitude_deg"], rw["he_latitude_deg"], rw["he_longitude_deg"]
    )
    ends = []
    for end, other, bearing in (("le", "he", coord_bearing), ("he", "le", (coord_bearing + 180) % 360)):
        published = rw[f"{end}_heading_degT"]
        from_other = (rw[f"{other}_heading_degT"] + 180) % 360
        from_ident = _ident_heading(rw[f"{end}_ident"])
        heading = published.fillna(bearing).fillna(from_other).fillna(from_ident)
        source = np.select(
            [published.notna(), bearing.notna(), from_other.notna(), from_ident.notna()],
            ["published_true", "threshold_coords", "opposite_end", "ident_magnetic"],
            default="unknown",
        )
        ends.append(pd.DataFrame({
            "airport_ident": rw["airport_ident"],
            "runway": rw[f"{end}_ident"],
            "heading_true": heading,
            "heading_source": source,
            "length_ft": rw["length_ft"],
            "surface": rw["surface"],
        }))
    out = pd.concat(ends, ignore_index=True)
    return out[out["heading_true"].notna() & out["runway"].notna()].reset_index(drop=True)


def _metar_station(airports: pd.DataFrame) -> pd.Series:
    station = pd.Series(None, index=airports.index, dtype=object)
    for col in ("ident", "gps_code", "icao_code"):  # later columns win
        valid = airports[col].astype(str).str.fullmatch(ICAO_RE)
        station = station.where(~valid, airports[col])
    return station


@dataclass
class ReferenceData:
    airports: pd.DataFrame
    runway_ends: pd.DataFrame

    def __post_init__(self):
        self._lat = np.radians(self.airports["latitude_deg"].to_numpy())
        self._lon = np.radians(self.airports["longitude_deg"].to_numpy())
        self._ends_by_airport = dict(tuple(self.runway_ends.groupby("airport_ident")))

    def nearest_airport(self, lat: float, lon: float, max_km: float) -> Optional[tuple[pd.Series, float]]:
        lat_r, lon_r = np.radians(lat), np.radians(lon)
        a = (
            np.sin((self._lat - lat_r) / 2) ** 2
            + np.cos(lat_r) * np.cos(self._lat) * np.sin((self._lon - lon_r) / 2) ** 2
        )
        dist = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
        i = int(np.argmin(dist))
        if dist[i] > max_km:
            return None
        return self.airports.iloc[i], float(dist[i])

    def airports_within(self, lat: float, lon: float, max_km: float) -> pd.DataFrame:
        """Airports within max_km, with a dist_km column, nearest first."""
        lat_r, lon_r = np.radians(lat), np.radians(lon)
        a = (
            np.sin((self._lat - lat_r) / 2) ** 2
            + np.cos(lat_r) * np.cos(self._lat) * np.sin((self._lon - lon_r) / 2) ** 2
        )
        dist = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
        near = dist <= max_km
        return self.airports[near].assign(dist_km=dist[near]).sort_values("dist_km")

    def best_runway(self, airport_ident: str, track: Optional[float]) -> Optional[tuple[pd.Series, float]]:
        """Runway end whose heading best matches the aircraft's track."""
        ends = self._ends_by_airport.get(airport_ident)
        if ends is None or track is None or np.isnan(track):
            return None
        diffs = ((ends["heading_true"] - track + 180) % 360 - 180).abs()
        i = diffs.to_numpy().argmin()
        return ends.iloc[i], float(diffs.iloc[i])


def load_reference() -> ReferenceData:
    runway_ends = _runway_ends(_cached_csv(RUNWAYS_URL, "runways.csv"))
    airports = _cached_csv(AIRPORTS_URL, "airports.csv")
    airports = airports[
        airports["type"].isin(AIRPORT_TYPES) & airports["ident"].isin(runway_ends["airport_ident"])
    ].reset_index(drop=True)
    airports["metar_station"] = _metar_station(airports)
    countries = _cached_csv(COUNTRIES_URL, "countries.csv").set_index("code")["name"]
    airports["country_name"] = airports["iso_country"].map(countries).fillna(airports["iso_country"])
    return ReferenceData(airports=airports, runway_ends=runway_ends)
