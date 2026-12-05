"""Match one day's trajectories against icing evidence and write
data/icing/icing_exposures_{day}.csv (one row per flight x evidence) and
data/icing/icing_flights_{day}.csv (one row per exposed flight)."""
from __future__ import annotations

import datetime as dt
import logging
from typing import Optional

import numpy as np
import pandas as pd

from aircraft_tracker.config import DATA_DIR

from . import gfs, wx_sources
from .geometry import haversine_km, points_in_polygon, polygon_bbox
from .model import icing_potential
from .trajectories import load_trajectories

ICING_DIR = DATA_DIR / "icing"

PIREP_RADIUS_KM = 40.0
PIREP_TIME_WINDOW_S = 60 * 60
PIREP_LEVEL_TOL_FT = 2000.0  # around the reported flight level when no layer is given
PIREP_LAYER_MARGIN_FT = 1000.0  # around a reported base/top layer
# A position this close to the report is probably the aircraft that filed it.
REPORTER_MAX_KM, REPORTER_MAX_FT, REPORTER_MAX_S = 10.0, 1000.0, 10 * 60

log = logging.getLogger(__name__)


def _iso(ts) -> Optional[str]:
    if ts is None or pd.isna(ts):
        return None
    return dt.datetime.fromtimestamp(float(ts), tz=dt.timezone.utc).isoformat(timespec="seconds")


def _time_slice(traj: pd.DataFrame, t0: float, t1: float) -> pd.DataFrame:
    """Rows with t0 <= time <= t1 (traj is sorted by time)."""
    times = traj["time"].to_numpy()
    return traj.iloc[np.searchsorted(times, t0, "left"):np.searchsorted(times, t1, "right")]


def _summarize(hits: pd.DataFrame, **fields) -> list[dict]:
    rows = []
    for flight_id, g in hits.groupby("flight_id"):
        first = g.iloc[0]
        rows.append({
            "flight_id": flight_id,
            "icao24": first["icao24"],
            "callsign": first["callsign"],
            "first_time_utc": _iso(g["time"].min()),
            "last_time_utc": _iso(g["time"].max()),
            "duration_min": round((g["time"].max() - g["time"].min()) / 60, 1),
            "n_positions": len(g),
            "n_reported_positions": int((~g["interpolated"]).sum()),
            "min_alt_ft": round(g["alt_ft"].min()),
            "max_alt_ft": round(g["alt_ft"].max()),
            "entry_lat": round(first["lat"], 4),
            "entry_lon": round(first["lon"], 4),
            **fields,
        })
    return rows


def match_advisories(traj: pd.DataFrame, advisories: list[wx_sources.Advisory]) -> list[dict]:
    rows = []
    for adv in advisories:
        cand = _time_slice(traj, adv.valid_from, adv.valid_to)
        lon_min, lat_min, lon_max, lat_max = polygon_bbox(adv.polygon)
        cand = cand[
            cand["alt_ft"].between(adv.base_ft, adv.top_ft)
            & cand["lat"].between(lat_min, lat_max)
            & cand["lon"].between(lon_min, lon_max)
        ]
        if cand.empty:
            continue
        hits = cand[points_in_polygon(cand["lon"].to_numpy(), cand["lat"].to_numpy(), adv.polygon)]
        rows += _summarize(
            hits,
            evidence_kind="area",
            source=adv.source,
            evidence_id=adv.advisory_id,
            severity=adv.severity,
            severity_rank=wx_sources.SEVERITY_RANK.get(adv.severity, 0),
            evidence_base_ft=adv.base_ft,
            evidence_top_ft=adv.top_ft,
            evidence_valid=f"{_iso(adv.valid_from)} / {_iso(adv.valid_to)}",
            evidence_text=adv.text.replace("\n", " ")[:300],
        )
    return rows


def _pirep_layer(p: dict) -> Optional[tuple[float, float]]:
    """Reported icing layer in ft (base, top); the flight level when no layer is given."""
    bases = [p.get(k) for k in ("icgBas1", "icgBas2") if p.get(k) is not None]
    tops = [p.get(k) for k in ("icgTop1", "icgTop2") if p.get(k) is not None]
    if bases or tops:
        lo = min(bases) * 100 if bases else max(tops) * 100
        hi = max(tops) * 100 if tops else min(bases) * 100
        return lo, hi
    if p.get("fltLvl"):
        return p["fltLvl"] * 100, p["fltLvl"] * 100
    return None


def _pirep_band(p: dict) -> Optional[tuple[float, float]]:
    layer = _pirep_layer(p)
    if layer is None:
        return None
    margin = PIREP_LEVEL_TOL_FT if layer[0] == layer[1] else PIREP_LAYER_MARGIN_FT
    return layer[0] - margin, layer[1] + margin


def match_pireps(traj: pd.DataFrame, pireps: list[dict], radius_km: float = PIREP_RADIUS_KM) -> list[dict]:
    rows = []
    deg_lat = radius_km / 111.0
    for p in pireps:
        band = _pirep_band(p)
        if band is None or p.get("lat") is None:
            continue
        t = float(p["obsTime"])
        cand = _time_slice(traj, t - PIREP_TIME_WINDOW_S, t + PIREP_TIME_WINDOW_S)
        deg_lon = deg_lat / max(np.cos(np.radians(p["lat"])), 0.05)
        cand = cand[
            cand["alt_ft"].between(*band)
            & cand["lat"].between(p["lat"] - deg_lat, p["lat"] + deg_lat)
            & cand["lon"].between(p["lon"] - deg_lon, p["lon"] + deg_lon)
        ]
        if cand.empty:
            continue
        dist = haversine_km(cand["lat"].to_numpy(), cand["lon"].to_numpy(), p["lat"], p["lon"])
        layer_lo, layer_hi = _pirep_layer(p)
        hits = cand[dist <= radius_km].assign(
            dist_km=dist[dist <= radius_km],
            dt_s=lambda d: (d["time"] - t).abs(),
            # vertical distance to the reported layer (0 inside it)
            dalt_ft=lambda d: np.maximum(layer_lo - d["alt_ft"], 0) + np.maximum(d["alt_ft"] - layer_hi, 0),
        )
        intensity = " / ".join(x for x in (p.get("icgInt1"), p.get("icgInt2")) if x)
        kind = " / ".join(x for x in (p.get("icgType1"), p.get("icgType2")) if x)
        main_int = (p.get("icgInt1") or p.get("icgInt2") or "").upper()
        for row in _summarize(
            hits,
            evidence_kind="report",
            source=p.get("pirepType") or "PIREP",
            evidence_id=f"{p.get('obsTime')} {p.get('lat')},{p.get('lon')} FL{p.get('fltLvl')}",
            severity=intensity,
            severity_rank=wx_sources.SEVERITY_RANK.get(main_int, 0),
            evidence_base_ft=band[0],
            evidence_top_ft=band[1],
            evidence_valid=_iso(t),
            evidence_text=(p.get("rawOb") or "")[:300],
            pirep_icing_type=kind,
            pirep_aircraft_type=p.get("acType"),
            pirep_temp_c=p.get("temp"),
        ):
            g = hits[hits["flight_id"] == row["flight_id"]]
            row["pirep_min_dist_km"] = round(g["dist_km"].min(), 1)
            row["pirep_min_dt_min"] = round(g["dt_s"].min() / 60, 1)
            row["pirep_min_dalt_ft"] = round(g["dalt_ft"].min())
            row["possible_reporter"] = bool(
                ((g["dist_km"] <= REPORTER_MAX_KM) & (g["dt_s"] <= REPORTER_MAX_S) & (g["dalt_ft"] <= REPORTER_MAX_FT)).any()
            )
            rows.append(row)
    return rows


def _model_rows(pts: pd.DataFrame, hits: pd.DataFrame, evidence_id: str, severity: str, text: str) -> list[dict]:
    if hits.empty:
        return []
    rows = _summarize(hits, evidence_kind="model", source="MODEL", evidence_id=evidence_id,
                      severity=severity, severity_rank=0, evidence_text=text)
    # A flight can cross several separate icing-potential stretches, so
    # duration_min overstates it; minutes_in_icing counts the time inside.
    step = pts.sort_values(["flight_id", "time"]).groupby("flight_id")["time"].diff().groupby(pts["flight_id"]).median()
    named = {"n": ("time", "size")}
    for col, how in (("model_temp_c", "min"), ("model_rh", "max"), ("model_code", "max")):
        if col in hits:
            named[{"model_temp_c": "model_min_temp_c", "model_rh": "model_max_rh", "model_code": "model_max_code"}[col]] = (col, how)
    agg = hits.groupby("flight_id").agg(**named)
    agg["model_minutes_in_icing"] = (agg["n"] * step.reindex(agg.index).fillna(0) / 60).round(1)
    extra = agg.drop(columns="n").to_dict("index")
    return [{**row, **extra[row["flight_id"]]} for row in rows]


def match_model(traj: pd.DataFrame, day: dt.date, max_locations: int) -> list[dict]:
    """Model icing potential along every trajectory: the global GFS grids
    (gfs.py) when they exist for the day, otherwise Open-Meteo, which is
    limited to max_locations grid cells."""
    if gfs.day_path(day).exists():
        pts = traj[traj["alt_ft"] <= gfs.LEVELS_FT[-1] + 1500].copy()
        pts["model_code"] = gfs.at_points(pts["time"].to_numpy(), pts["lat"].to_numpy(),
                                          pts["lon"].to_numpy(), pts["alt_ft"].to_numpy())
        pts = pts[pts["model_code"] >= 0]
        hits = pts[pts["model_code"] >= gfs.POTENTIAL]
        if hits.empty:
            return []
        # one row per flight, labelled by the strongest model signal met
        slw = hits.groupby("flight_id")["model_code"].transform("max") >= gfs.SLW
        rows = []
        for sev, part in (("supercooled liquid", hits[slw]), ("potential", hits[~slw])):
            rows += _model_rows(pts, part, "GFS 0.25 deg", sev,
                                "GFS: -20..0 C and RH >= 85 % at flight level"
                                + (", with model cloud liquid water" if sev != "potential" else ""))
        return rows
    pts = icing_potential(traj, day, max_locations=max_locations)
    return _model_rows(pts, pts[pts["model_icing"]], "open-meteo T/RH", "potential",
                       "Supercooled (-20..0 C) and RH >= 85 % at flight level")


def flight_summary(exposures: pd.DataFrame) -> pd.DataFrame:
    e = exposures.copy()
    for col in ("possible_reporter", "model_minutes_in_icing"):
        if col not in e:
            e[col] = np.nan
    e["is_area"] = e["evidence_kind"] == "area"
    e["is_report"] = e["evidence_kind"] == "report"
    e["possible_reporter"] = e["possible_reporter"].astype("boolean").fillna(False)
    return (
        e.groupby("flight_id")
        .agg(
            icao24=("icao24", "first"),
            callsign=("callsign", "first"),
            first_exposure_utc=("first_time_utc", "min"),
            sources=("source", lambda s: ",".join(sorted(s.unique()))),
            max_severity_rank=("severity_rank", "max"),
            n_advisory_areas=("is_area", "sum"),
            n_icing_pireps_nearby=("is_report", "sum"),
            possible_pirep_reporter=("possible_reporter", "any"),
            model_minutes_in_icing=("model_minutes_in_icing", "sum"),
            min_alt_ft=("min_alt_ft", "min"),
            max_alt_ft=("max_alt_ft", "max"),
        )
        .reset_index()
        .sort_values(["max_severity_rank", "n_icing_pireps_nearby", "n_advisory_areas", "model_minutes_in_icing"],
                     ascending=False)
    )


def run(
    day: dt.date,
    use_model: bool = True,
    model_max_locations: int = 1000,
    step_s: int = 120,
    gap_minutes: int = 15,
    pirep_radius_km: float = PIREP_RADIUS_KM,
    refresh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    traj = load_trajectories(day, gap_minutes=gap_minutes, step_s=step_s)
    data = wx_sources.fetch_day(day, refresh=refresh)
    advisories, skipped = wx_sources.advisories(data)
    stats = {
        "flights": traj["flight_id"].nunique(),
        "advisories": len(advisories),
        "advisories_skipped": skipped,
        "icing_pireps": len(data.get("pirep", [])),
    }

    rows = match_advisories(traj, advisories) + match_pireps(traj, data.get("pirep", []), pirep_radius_km)
    if use_model:
        rows += match_model(traj, day, model_max_locations)
    exposures = pd.DataFrame(rows)

    ICING_DIR.mkdir(parents=True, exist_ok=True)
    exp_path = ICING_DIR / f"icing_exposures_{day.isoformat()}.csv"
    flights_path = ICING_DIR / f"icing_flights_{day.isoformat()}.csv"
    if exposures.empty:
        summary = pd.DataFrame()
    else:
        exposures = exposures.sort_values(["flight_id", "first_time_utc"])
        summary = flight_summary(exposures)
    exposures.to_csv(exp_path, index=False)
    summary.to_csv(flights_path, index=False)
    log.info("Wrote %s (%d rows) and %s (%d flights)", exp_path, len(exposures), flights_path, len(summary))
    return exposures, summary, stats
