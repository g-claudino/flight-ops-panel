"""Forecast vs observed icing: verify icing advisories (and the simple
model T/RH rule, from the GFS grids or Open-Meteo) against pilot reports, the way NCAR/NOAA verify icing
forecasts (Brown et al. 1997, Weather and Forecasting 12, 890-914):

  PODy      share of icing ("yes") PIREPs inside a valid advisory, at their level
  PODy MOD+ the same for moderate-or-greater reports
  PODn      share of "no icing" (NEG) PIREPs outside every advisory
  TSS       PODy + PODn - 1 (0 = no skill, 1 = perfect)
  area %    share of the domain's area covered by the product (time-averaged)
  volume %  share of the domain's airspace (surface-FL300) covered

PIREPs are not a random sample: pilots must report icing but rarely report
its absence, so the false-alarm ratio can't be estimated; the coverage
numbers stand in for it (a product that covers everything has PODy = 1).
"""
from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pandas as pd
import requests

from aircraft_tracker.config import DATA_DIR

from . import gfs, wx_sources
from .geometry import points_in_polygon, polygon_bbox
from .model import icing_potential

VERIFY_DIR = DATA_DIR / "icing"
US_DOMAIN = (24.0, -126.0, 50.0, -66.0)  # lat_min, lon_min, lat_max, lon_max
GRID_DEG = 0.5
LEVELS_FT = np.arange(1000, 30001, 1000)
# Moderate-or-greater as in NOAA GSD-50 Table 2.2, where a "Light-Mod" PIREP maps to Moderate.
MOD_PLUS = {"LGT-MOD", "MOD", "MOD-SEV", "SEV", "HVY", "EXTRM"}
# product -> (advisory sources it includes, PIREP domain)
PRODUCTS = {
    "G-AIRMET": ({"G-AIRMET"}, "us"),
    "US SIGMET/AIRMET": ({"US_SIGMET", "US_AIRMET"}, "us"),
    "Any US advisory": ({"G-AIRMET", "US_SIGMET", "US_AIRMET"}, "us"),
    "International SIGMET": ({"SIGMET"}, "non_us"),
}
MODEL_PRODUCT = "Model T/RH rule (US)"  # Open-Meteo, used when there is no GFS grid for the day
# global GFS grids (gfs.py): product -> lowest icing code that counts as "forecast"
GFS_PRODUCTS = {"GFS T/RH rule (US)": gfs.POTENTIAL, "GFS supercooled liquid (US)": gfs.SLW}
COUNT_COLUMNS = ["n_yes", "hit_yes", "n_mod", "hit_mod", "n_no", "correct_no"]

log = logging.getLogger(__name__)


def _layer(p: dict):
    """Reported icing layer in ft (base, top), or the flight level."""
    bases = [p.get(k) for k in ("icgBas1", "icgBas2") if p.get(k) is not None]
    tops = [p.get(k) for k in ("icgTop1", "icgTop2") if p.get(k) is not None]
    if bases or tops:
        lo = min(bases) * 100 if bases else max(tops) * 100
        hi = max(tops) * 100 if tops else min(bases) * 100
        return float(min(lo, hi)), float(max(lo, hi))
    if p.get("fltLvl"):
        return float(p["fltLvl"]) * 100, float(p["fltLvl"]) * 100
    return None


def pirep_table(data: dict) -> pd.DataFrame:
    rows = []
    for kind, records in (("yes", data.get("pirep", [])), ("no", data.get("pirep_neg", []))):
        for p in records:
            layer = _layer(p)
            if layer is None or p.get("lat") is None:
                continue
            intensity = (p.get("icgInt1") or p.get("icgInt2") or "").upper()
            if kind == "yes" and wx_sources.SEVERITY_RANK.get(intensity, 0) < 2:
                continue  # trace or unparsed: not counted as a "yes" (as in the NCAR studies, LGT+)
            rows.append({
                "kind": kind, "time": float(p["obsTime"]), "lat": float(p["lat"]), "lon": float(p["lon"]),
                "lo_ft": layer[0], "hi_ft": layer[1], "intensity": intensity,
                "mod_plus": kind == "yes" and intensity in MOD_PLUS,
                "ac_type": p.get("acType"), "raw": p.get("rawOb"),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    lat0, lon0, lat1, lon1 = US_DOMAIN
    df["in_us"] = df["lat"].between(lat0, lat1) & df["lon"].between(lon0, lon1)
    return df.drop_duplicates(["kind", "time", "lat", "lon", "lo_ft"]).reset_index(drop=True)


def _inside(pireps: pd.DataFrame, advisories: list) -> np.ndarray:
    """True where a PIREP falls in any of the advisories (time, level, area)."""
    hit = np.zeros(len(pireps), dtype=bool)
    t, lat, lon = pireps["time"].to_numpy(), pireps["lat"].to_numpy(), pireps["lon"].to_numpy()
    lo, hi = pireps["lo_ft"].to_numpy(), pireps["hi_ft"].to_numpy()
    for adv in advisories:
        x0, y0, x1, y1 = polygon_bbox(adv.polygon)
        cand = (~hit & (t >= adv.valid_from) & (t <= adv.valid_to) & (lo <= adv.top_ft) & (hi >= adv.base_ft)
                & (lat >= y0) & (lat <= y1) & (lon >= x0) & (lon <= x1))
        if cand.any():
            idx = np.flatnonzero(cand)
            hit[idx[points_in_polygon(lon[idx], lat[idx], adv.polygon)]] = True
    return hit


def coverage(advisories: list, day: dt.date) -> tuple[float, float]:
    """Time-averaged share of the US domain's area and airspace (surface to
    FL300) inside the advisories, sampled hourly on a 0.5-degree grid."""
    if not advisories:
        return 0.0, 0.0
    lat0, lon0, lat1, lon1 = US_DOMAIN
    glat, glon = np.meshgrid(np.arange(lat0, lat1 + 1e-9, GRID_DEG), np.arange(lon0, lon1 + 1e-9, GRID_DEG), indexing="ij")
    glat, glon = glat.ravel(), glon.ravel()
    inside = [points_in_polygon(glon, glat, a.polygon) for a in advisories]  # per advisory, per grid point
    day_start = dt.datetime.combine(day, dt.time(), tzinfo=dt.timezone.utc).timestamp()
    areas, volumes = [], []
    for hour in range(24):
        t = day_start + hour * 3600
        area = np.zeros(glat.size, dtype=bool)
        vol = np.zeros((glat.size, LEVELS_FT.size), dtype=bool)
        for adv, ins in zip(advisories, inside):
            if adv.valid_from <= t <= adv.valid_to and ins.any():
                area |= ins
                in_band = (LEVELS_FT >= adv.base_ft) & (LEVELS_FT <= adv.top_ft)
                vol |= ins[:, None] & in_band[None, :]
        areas.append(area.mean())
        volumes.append(vol.mean())
    return 100 * float(np.mean(areas)), 100 * float(np.mean(volumes))


def gfs_coverage(day: dt.date, threshold: int) -> tuple[float, float]:
    """Time-averaged share of the US domain's area (any level) and airspace
    (1000-300 hPa) where the GFS grid has an icing code >= threshold."""
    grid = gfs.load_day(day)
    if grid is None:
        return np.nan, np.nan
    lat0, lon0, lat1, lon1 = US_DOMAIN
    lats, lons = gfs.grid_lat_lon()
    rows = np.where((lats >= lat0) & (lats <= lat1))[0]
    cols = np.where((lons >= lon0 + 360) & (lons <= lon1 + 360))[0]
    flagged = grid.codes[:, :, rows][:, :, :, cols] >= threshold  # time, level, lat, lon
    return 100 * float(flagged.any(axis=1).mean()), 100 * float(flagged.mean())


def _counts(df: pd.DataFrame, forecast: pd.Series) -> dict:
    yes, no = df["kind"] == "yes", df["kind"] == "no"
    return {
        "n_yes": int(yes.sum()), "hit_yes": int((yes & forecast).sum()),
        "n_mod": int(df["mod_plus"].sum()), "hit_mod": int((df["mod_plus"] & forecast).sum()),
        "n_no": int(no.sum()), "correct_no": int((no & ~forecast).sum()),
    }


def scores(counts: pd.DataFrame) -> pd.DataFrame:
    """Adds PODy, PODy MOD+, PODn and TSS to a table of summed counts."""
    out = counts.copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        out["PODy"] = out["hit_yes"] / out["n_yes"].replace(0, np.nan)
        out["PODy_mod"] = out["hit_mod"] / out["n_mod"].replace(0, np.nan)
        out["PODn"] = out["correct_no"] / out["n_no"].replace(0, np.nan)
    out["TSS"] = out["PODy"] + out["PODn"] - 1
    # NOAA GSD-50 (Wandishin & Etherton 2013) style, for products that forecast
    # moderate-or-greater (MOG) icing: hit = MOG report inside; false alarm =
    # lighter-than-MOG or no-icing report inside. POFD = false alarms / all
    # non-MOG reports; PSS (Peirce skill score) = POD(MOG) - POFD.
    non_mog = (out["n_yes"] - out["n_mod"]) + out["n_no"]
    non_mog_inside = (out["hit_yes"] - out["hit_mod"]) + (out["n_no"] - out["correct_no"])
    with np.errstate(invalid="ignore", divide="ignore"):
        out["POFD_mog"] = non_mog_inside / non_mog.replace(0, np.nan)
    out["PSS_mog"] = out["PODy_mod"] - out["POFD_mog"]
    return out


def verify_day(day: dt.date, use_model: bool = True, model_max_locations: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-PIREP table, per-product summary) and writes both to data/icing/."""
    data = wx_sources.fetch_day(day)
    advisories, _ = wx_sources.advisories(data)
    pireps = pirep_table(data)
    rows = []
    if not pireps.empty:
        for product, (sources, domain) in PRODUCTS.items():
            advs = [a for a in advisories if a.source in sources]
            flag = pd.Series(_inside(pireps, advs), index=pireps.index)
            pireps[f"in_{product}"] = flag
            sub = pireps[pireps["in_us"]] if domain == "us" else pireps[~pireps["in_us"]]
            area, volume = coverage(advs, day) if domain == "us" else (np.nan, np.nan)
            rows.append({"date": day.isoformat(), "product": product, **_counts(sub, flag[sub.index]),
                         "area_pct": round(area, 2), "volume_pct": round(volume, 2), "n_areas": len(advs)})

        if use_model and gfs.day_path(day).exists():
            code = gfs.at_points(pireps["time"].to_numpy(), pireps["lat"].to_numpy(), pireps["lon"].to_numpy(),
                                 ((pireps["lo_ft"] + pireps["hi_ft"]) / 2).to_numpy())
            pireps["gfs_code"] = code
            rated = pireps["in_us"] & (code >= 0)
            for product, threshold in GFS_PRODUCTS.items():
                flag = pd.Series(code >= threshold, index=pireps.index)
                pireps[f"in_{product}"] = flag
                area, volume = gfs_coverage(day, threshold)
                rows.append({"date": day.isoformat(), "product": product,
                             **_counts(pireps[rated], flag[rated]),
                             "area_pct": round(area, 2), "volume_pct": round(volume, 2), "n_areas": 0})
        elif use_model:
            us = pireps[pireps["in_us"]]
            pts = pd.DataFrame({
                "flight_id": us.index.astype(str), "icao24": "", "time": us["time"], "lat": us["lat"],
                "lon": us["lon"], "alt_ft": (us["lo_ft"] + us["hi_ft"]) / 2, "interpolated": False,
            })
            try:
                model = icing_potential(pts, day, max_locations=model_max_locations) if len(pts) else pts
            except requests.RequestException as exc:
                log.warning("Model check skipped (Open-Meteo unavailable: %s); rerun later to add it", exc)
                model = pts.iloc[0:0]
            if len(model) and "model_temp_c" in model:
                pireps.loc[model.index, "model_temp_c"] = model["model_temp_c"]
                pireps.loc[model.index, "model_rh"] = model["model_rh"]
                pireps.loc[model.index, f"in_{MODEL_PRODUCT}"] = model["model_icing"]
                rated = pireps.loc[model.index[model["model_temp_c"].notna()]]
                flag = rated[f"in_{MODEL_PRODUCT}"].astype(bool)
                rows.append({"date": day.isoformat(), "product": MODEL_PRODUCT, **_counts(rated, flag),
                             "area_pct": np.nan, "volume_pct": np.nan, "n_areas": 0})

    summary = pd.DataFrame(rows, columns=["date", "product", *COUNT_COLUMNS, "area_pct", "volume_pct", "n_areas"])
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(VERIFY_DIR / f"icing_verification_{day.isoformat()}.csv", index=False)
    if not pireps.empty:
        pireps.assign(time_utc=pd.to_datetime(pireps["time"], unit="s", utc=True)).to_csv(
            VERIFY_DIR / f"icing_verification_pireps_{day.isoformat()}.csv", index=False)
    log.info("Icing verification %s: %d yes / %d no PIREP(s), %d product(s)",
             day, int((pireps.get("kind") == "yes").sum()) if len(pireps) else 0,
             int((pireps.get("kind") == "no").sum()) if len(pireps) else 0, len(summary))
    return pireps, summary
