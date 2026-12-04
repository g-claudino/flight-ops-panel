"""Match a day's detected takeoffs or landings with the METAR in force at
the airport and compute the crosswind on the runway that was most likely
used."""
from __future__ import annotations

import datetime as dt
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from aircraft_tracker.storage import events_path
from metar_tracker.metar_client import MetarClient
from metar_tracker.storage import METAR_DIR, append_metars

from .airports import ReferenceData, load_reference
from .wind import crosswind_category, wind_components

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CROSSWIND_DIR = PROJECT_ROOT / "data" / "crosswind"

FT_TO_M = 0.3048
GROUND_MATCH_MAX_KM = 5.0
AIR_MATCH_MAX_KM = 15.0
CLIMBING_MAX_AGL_M = 900.0
TAKEOFF_ROLL_MIN_SPEED_MS = 25.0  # ~50 kt: a ground sample this fast is on the runway
GROUND_DETECTIONS = {"ground_to_air", "air_to_ground"}
# Aircraft last seen descending: project the descent forward on a standard
# 3-degree glide path and look for an airport near that touchdown point.
GLIDE_SLOPE_TAN = 0.0524
APPROACH_SEARCH_KM = 35.0
TOUCHDOWN_MATCH_MAX_KM = 6.0
APPROACH_MAX_BEARING_OFF_DEG = 35.0
METAR_RETENTION = dt.timedelta(days=15)
METAR_MAX_ENTRIES = 400
METAR_BATCH = 5
METAR_REQUEST_PAUSE_S = 0.7  # stays under NOAA's 100 requests/minute
TIME_DTYPE = "datetime64[ns, UTC]"  # merge_asof needs identical resolution on both sides
COMPONENT_COLUMNS = [
    "crosswind_kt", "crosswind_from", "headwind_kt", "gust_crosswind_kt", "max_crosswind_kt", "wind_variable",
]

log = logging.getLogger(__name__)


def _num(value) -> Optional[float]:
    return None if value is None or pd.isna(value) else float(value)


def _runway_confidence(diff: float, track_source: str, agl: Optional[float]) -> str:
    on_runway = track_source in ("takeoff_roll", "landing_rollout")
    if diff <= 15 and (on_runway or (agl is not None and agl <= 600)):
        return "high"
    if diff <= 30:
        return "medium"
    return "low"


def _ang_diff(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def _approach_airport(t: dict, ref: ReferenceData) -> Optional[tuple[pd.Series, float]]:
    """Airport an aircraft last seen descending was most likely landing at:
    ahead of it, near where a 3-degree descent from its height would end."""
    track, alt = _num(t["air_track"]), _num(t["air_altitude_m"])
    if track is None or alt is None:
        return None
    cand = ref.airports_within(t["air_lat"], t["air_lon"], APPROACH_SEARCH_KM)
    if cand.empty:
        return None
    agl = alt - cand["elevation_ft"].fillna(0).to_numpy() * FT_TO_M
    reach_km = np.clip(agl, 0, None) / GLIDE_SLOPE_TAN / 1000
    rad = np.radians(track)
    lat0 = t["air_lat"]
    td_lat = lat0 + reach_km * np.cos(rad) / 111.2
    td_lon = t["air_lon"] + reach_km * np.sin(rad) / (111.2 * np.cos(np.radians(lat0)))
    miss_km = np.hypot(
        (cand["latitude_deg"].to_numpy() - td_lat) * 111.2,
        (cand["longitude_deg"].to_numpy() - td_lon) * 111.2 * np.cos(np.radians(lat0)),
    )
    bearing = np.degrees(np.arctan2(
        (cand["longitude_deg"].to_numpy() - t["air_lon"]) * np.cos(np.radians(lat0)),
        cand["latitude_deg"].to_numpy() - lat0,
    )) % 360
    ahead = (_ang_diff(bearing, track) <= APPROACH_MAX_BEARING_OFF_DEG) | (cand["dist_km"].to_numpy() < 3)
    ok = ahead & (miss_km <= TOUCHDOWN_MATCH_MAX_KM) & (agl > -100)
    if not ok.any():
        return None
    i = int(np.argmin(np.where(ok, miss_km, np.inf)))
    return cand.iloc[i], float(cand["dist_km"].iloc[i])


def match_airports_and_runways(events: pd.DataFrame, ref: ReferenceData) -> pd.DataFrame:
    rows = []
    for t in events.to_dict("records"):
        landing = t.get("event") == "landing"
        if t["detection"] in GROUND_DETECTIONS and _num(t["ground_lat"]) is not None:
            match = ref.nearest_airport(t["ground_lat"], t["ground_lon"], GROUND_MATCH_MAX_KM)
        elif landing:
            match = _approach_airport(t, ref)
        else:
            match = ref.nearest_airport(t["air_lat"], t["air_lon"], AIR_MATCH_MAX_KM)
        if match is None:
            continue
        airport, dist_km = match

        elevation_m = (_num(airport["elevation_ft"]) or 0.0) * FT_TO_M
        air_alt = _num(t["air_altitude_m"])
        agl = None if air_alt is None else air_alt - elevation_m
        if t["detection"] not in GROUND_DETECTIONS and (agl is None or agl > CLIMBING_MAX_AGL_M):
            continue

        # On the runway (takeoff roll or landing rollout) the ground track is
        # the runway heading; otherwise use the initial climb / final approach.
        ground_speed = _num(t["ground_velocity_ms"])
        if ground_speed is not None and ground_speed >= TAKEOFF_ROLL_MIN_SPEED_MS and _num(t["ground_track"]) is not None:
            track, track_source = t["ground_track"], "landing_rollout" if landing else "takeoff_roll"
        else:
            track, track_source = _num(t["air_track"]), "final_approach" if landing else "climb_out"

        row = {
            **t,
            "airport_ident": airport["ident"],
            "airport_name": airport["name"],
            "airport_type": airport["type"],
            "airport_country": airport["country_name"],
            "airport_dist_km": round(dist_km, 2),
            "metar_station": airport["metar_station"],
            "air_agl_m": None if agl is None else round(agl),
            "track_used": track,
            "track_source": track_source,
            "runway": None,
            "runway_heading_true": None,
            "runway_heading_source": None,
            "track_runway_diff_deg": None,
            "runway_confidence": None,
        }
        runway = ref.best_runway(airport["ident"], track)
        if runway is not None:
            end_, diff = runway
            row.update(
                runway=end_["runway"],
                runway_heading_true=round(float(end_["heading_true"]), 1),
                runway_heading_source=end_["heading_source"],
                track_runway_diff_deg=round(diff, 1),
                runway_confidence=_runway_confidence(diff, track_source, agl),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _fetch_batch(client: MetarClient, stations: list[str], hours: float, end: dt.datetime) -> list[dict]:
    records = client.get_metars(stations, hours=hours, end_time=end)
    time.sleep(METAR_REQUEST_PAUSE_S)
    if len(records) >= METAR_MAX_ENTRIES and len(stations) > 1:
        half = len(stations) // 2
        return _fetch_batch(client, stations[:half], hours, end) + _fetch_batch(client, stations[half:], hours, end)
    if len(records) >= METAR_MAX_ENTRIES:
        log.warning("METAR response for %s hit the %d-entry cap; may be truncated", stations[0], METAR_MAX_ENTRIES)
    return records


def load_metars(stations: list[str], day: dt.date) -> pd.DataFrame:
    """METARs for `stations` covering `day` (plus 2h before midnight, so
    early takeoffs still find the previous report). Fetched from NOAA when
    the day is within its 15-day retention; otherwise read from the local
    cache that fetch_metar.py builds."""
    start = dt.datetime.combine(day, dt.time(), tzinfo=dt.timezone.utc) - dt.timedelta(hours=2)
    now = dt.datetime.now(dt.timezone.utc)
    end = min(start + dt.timedelta(hours=26), now)

    if now - start <= METAR_RETENTION:
        client = MetarClient()
        hours = (end - start).total_seconds() / 3600
        records = []
        for i in range(0, len(stations), METAR_BATCH):
            records += _fetch_batch(client, stations[i:i + METAR_BATCH], hours, end)
        append_metars(records)
        df = pd.DataFrame(records)
    else:
        log.warning("%s is older than NOAA's 15-day METAR retention; using local cache in %s", day, METAR_DIR)
        files = [METAR_DIR / f"metar_{d.isoformat()}.csv" for d in (day - dt.timedelta(days=1), day)]
        frames = [pd.read_csv(f) for f in files if f.exists()]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    if df.empty:
        return df
    df = df[df["icaoId"].isin(stations)].copy()
    df["metar_time"] = pd.to_datetime(df["obsTime"], unit="s", utc=True).astype(TIME_DTYPE)
    # The API omits keys like wgst entirely when no report in the batch has them.
    return df.reindex(columns=["icaoId", "metar_time", "wdir", "wspd", "wgst", "rawOb"])


def output_path(kind: str, day: dt.date) -> Path:
    return CROSSWIND_DIR / f"crosswind_{kind}s_{day.isoformat()}.csv"


def run(
    day: dt.date,
    threshold_kt: float = 10.0,
    metar_tolerance_min: int = 90,
    kind: str = "takeoff",
    ref: Optional[ReferenceData] = None,
) -> pd.DataFrame:
    """kind: "takeoff" or "landing"."""
    events_file = events_path(kind, day.isoformat())
    if not events_file.exists():
        raise FileNotFoundError(
            f"{events_file} not found. Run main.py to collect data, or extract_events.py {day} "
            "to build it from raw snapshots."
        )
    events = pd.read_csv(events_file) if events_file.stat().st_size > 1 else pd.DataFrame()
    log.info("Loaded %d %s candidate(s)", len(events), kind)
    if events.empty:
        return events

    matched = match_airports_and_runways(events, ref or load_reference())
    log.info("%d %s(s) matched to an airport", len(matched), kind)
    if matched.empty:
        return matched

    stations = sorted(matched["metar_station"].dropna().unique())
    metars = load_metars(stations, day)
    log.info("Loaded %d METAR(s) for %d station(s)", len(metars), len(stations))

    matched["event_time"] = pd.to_datetime(
        matched["est_time_utc"], utc=True, format="ISO8601"
    ).astype(TIME_DTYPE)
    matched = matched.sort_values("event_time")
    has_station = matched["metar_station"].notna()
    no_metar = matched[~has_station].assign(metar_time=pd.NaT, wdir=None, wspd=None, wgst=None, rawOb=None)
    if metars.empty:
        merged = matched.assign(metar_time=pd.NaT, wdir=None, wspd=None, wgst=None, rawOb=None)
    else:
        merged = pd.merge_asof(
            matched[has_station],
            metars.sort_values("metar_time"),
            left_on="event_time",
            right_on="metar_time",
            left_by="metar_station",
            right_by="icaoId",
            direction="backward",
            tolerance=pd.Timedelta(minutes=metar_tolerance_min),
        ).drop(columns="icaoId")
        merged = pd.concat([merged, no_metar], ignore_index=True).sort_values("event_time")
    merged["metar_time"] = pd.to_datetime(merged["metar_time"], utc=True).astype(TIME_DTYPE)

    components = [
        wind_components(r.wdir, r.wspd, r.wgst, r.runway_heading_true, r.rawOb if isinstance(r.rawOb, str) else "")
        if pd.notna(r.runway_heading_true) and pd.notna(r.metar_time) else {}
        for r in merged.itertuples()
    ]
    components = pd.DataFrame(components, columns=COMPONENT_COLUMNS)
    for col in ("crosswind_kt", "headwind_kt", "gust_crosswind_kt", "max_crosswind_kt"):
        components[col] = pd.to_numeric(components[col])
    merged = pd.concat([merged.reset_index(drop=True), components], axis=1)
    merged["metar_age_min"] = ((merged["event_time"] - merged["metar_time"]).dt.total_seconds() / 60).round(1)
    merged["crosswind_category"] = merged["crosswind_kt"].map(crosswind_category)
    merged["strong_crosswind"] = np.where(
        merged["crosswind_kt"].notna(), merged["crosswind_kt"] >= threshold_kt, None
    )

    CROSSWIND_DIR.mkdir(parents=True, exist_ok=True)
    out_path = output_path(kind, day)
    merged.drop(columns=["event_time"]).to_csv(out_path, index=False)
    log.info("Wrote %d row(s) to %s", len(merged), out_path)
    return merged
