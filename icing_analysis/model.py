"""Model-based icing potential along trajectories, from Open-Meteo's
archived forecasts (free for non-commercial use, global, no key):
https://open-meteo.com/en/docs/historical-forecast-api

Temperature and relative humidity are interpolated to each position's
altitude from pressure-level profiles. "Icing potential" uses the classic
first-guess rule: supercooled range (-20..0 degC) and near-saturated air
(RH >= 85 %). It flags where icing *could* occur, not where it did:
expect many false alarms, and no information on intensity.
"""
from __future__ import annotations

import datetime as dt
import logging
import time

import numpy as np
import pandas as pd
import requests

from .wx_sources import WX_DIR

API_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
LEVELS_HPA = [1000, 925, 850, 700, 600, 500, 400, 300]
GRID_DEG = 0.5
MAX_ALT_FT = 30000  # icing above ~FL300 is rare; skip to save requests
# Open-Meteo counts each location x (variables / 10) against 600 calls/min:
# 25 locations x 24 variables ~ 60 calls, so ~8 requests/min at most.
LOCATIONS_PER_REQUEST = 25
REQUEST_PAUSE_S = 7.0
RATE_LIMIT_WAIT_S = 65
MAX_RETRIES = 4
ICING_T_MIN_C, ICING_T_MAX_C, ICING_RH_MIN = -20.0, 0.0, 85.0
FT_TO_M = 0.3048

log = logging.getLogger(__name__)


def _grid(values: np.ndarray) -> np.ndarray:
    return np.round(values / GRID_DEG) * GRID_DEG


def _fetch_profiles(cells: pd.DataFrame, day: dt.date) -> pd.DataFrame:
    """Hourly pressure-level profiles for each (grid_lat, grid_lon) cell."""
    hourly = [f"{v}_{p}hPa" for p in LEVELS_HPA for v in ("temperature", "relative_humidity", "geopotential_height")]
    frames = []
    session = requests.Session()
    for i in range(0, len(cells), LOCATIONS_PER_REQUEST):
        chunk = cells.iloc[i:i + LOCATIONS_PER_REQUEST]
        for attempt in range(MAX_RETRIES + 1):
            resp = session.get(API_URL, params={
                "latitude": ",".join(f"{v:.2f}" for v in chunk["grid_lat"]),
                "longitude": ",".join(f"{v:.2f}" for v in chunk["grid_lon"]),
                "start_date": day.isoformat(),
                "end_date": day.isoformat(),
                "hourly": ",".join(hourly),
                "timezone": "GMT",
            }, timeout=60)
            if resp.status_code != 429 or attempt == MAX_RETRIES:
                break
            log.warning("Open-Meteo rate limit hit; waiting %d s (retry %d/%d)", RATE_LIMIT_WAIT_S, attempt + 1, MAX_RETRIES)
            time.sleep(RATE_LIMIT_WAIT_S)
        resp.raise_for_status()
        payload = resp.json()
        payload = payload if isinstance(payload, list) else [payload]
        for (glat, glon), loc in zip(chunk[["grid_lat", "grid_lon"]].itertuples(index=False), payload):
            h = loc["hourly"]
            # Unit-agnostic epoch seconds (pandas 3 may parse to us or s resolution).
            hours = (pd.to_datetime(h["time"], utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)
            for p in LEVELS_HPA:
                frames.append(pd.DataFrame({
                    "grid_lat": glat, "grid_lon": glon, "hour": hours, "level": p,
                    "temp_c": h[f"temperature_{p}hPa"],
                    "rh": h[f"relative_humidity_{p}hPa"],
                    "gh_m": h[f"geopotential_height_{p}hPa"],
                }))
        log.info("Open-Meteo: %d/%d location(s)", min(i + LOCATIONS_PER_REQUEST, len(cells)), len(cells))
        time.sleep(REQUEST_PAUSE_S)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_profiles(cells: pd.DataFrame, day: dt.date) -> pd.DataFrame:
    """Profiles for the requested cells, reusing the on-disk cache."""
    cache = WX_DIR / f"model_profiles_{day.isoformat()}.parquet"
    cached = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["grid_lat", "grid_lon"])
    have = set(zip(cached["grid_lat"], cached["grid_lon"]))
    missing = cells[[(a, b) not in have for a, b in zip(cells["grid_lat"], cells["grid_lon"])]]
    if len(missing):
        fresh = _fetch_profiles(missing, day)
        cached = pd.concat([cached, fresh], ignore_index=True) if len(cached) else fresh
        WX_DIR.mkdir(parents=True, exist_ok=True)
        cached.to_parquet(cache, index=False)
    return cached


def icing_potential(traj: pd.DataFrame, day: dt.date, max_locations: int = 1000) -> pd.DataFrame:
    """Adds model_temp_c, model_rh and model_icing (bool) to positions at
    or below MAX_ALT_FT. Returns only those positions."""
    pts = traj[(traj["alt_ft"] <= MAX_ALT_FT)].copy()
    if pts.empty:
        return pts.assign(model_temp_c=np.nan, model_rh=np.nan, model_icing=False)
    pts["grid_lat"] = _grid(pts["lat"].to_numpy())
    pts["grid_lon"] = _grid(pts["lon"].to_numpy())
    pts.loc[pts["grid_lon"] >= 180, "grid_lon"] -= 360

    cells = pts.groupby(["grid_lat", "grid_lon"]).size().rename("n").reset_index()
    if len(cells) > max_locations:
        log.warning(
            "%d model grid cells needed, capping at the %d busiest (--model-max-locations); "
            "positions elsewhere get no model data", len(cells), max_locations,
        )
        cells = cells.nlargest(max_locations, "n")
    profiles = load_profiles(cells[["grid_lat", "grid_lon"]], day)
    if profiles.empty:
        return pts.assign(model_temp_c=np.nan, model_rh=np.nan, model_icing=False)

    # One row per (cell, hour) with the 8 levels side by side, lowest level first.
    wide = profiles.pivot_table(index=["grid_lat", "grid_lon", "hour"], columns="level",
                                values=["temp_c", "rh", "gh_m"])
    wide = wide.reindex(columns=pd.MultiIndex.from_product([["temp_c", "rh", "gh_m"], LEVELS_HPA]))
    day_start = dt.datetime.combine(day, dt.time(), tzinfo=dt.timezone.utc).timestamp()
    pts["hour"] = np.clip(np.round(pts["time"] / 3600) * 3600, day_start, day_start + 23 * 3600).astype("int64")
    key = pd.MultiIndex.from_frame(pts[["grid_lat", "grid_lon", "hour"]])
    prof = wide.reindex(key)
    gh, temp, rh = (prof[v].to_numpy(dtype=float) for v in ("gh_m", "temp_c", "rh"))

    alt_m = pts["alt_ft"].to_numpy() * FT_TO_M
    upper = np.clip((gh <= alt_m[:, None]).sum(axis=1), 1, len(LEVELS_HPA) - 1)
    lower = upper - 1
    rows = np.arange(len(pts))
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.clip((alt_m - gh[rows, lower]) / (gh[rows, upper] - gh[rows, lower]), 0, 1)
    pts["model_temp_c"] = np.round(temp[rows, lower] + w * (temp[rows, upper] - temp[rows, lower]), 1)
    pts["model_rh"] = np.round(rh[rows, lower] + w * (rh[rows, upper] - rh[rows, lower]), 0)
    pts["model_icing"] = (
        pts["model_temp_c"].between(ICING_T_MIN_C, ICING_T_MAX_C) & (pts["model_rh"] >= ICING_RH_MIN)
    )
    return pts.drop(columns=["grid_lat", "grid_lon", "hour"])
