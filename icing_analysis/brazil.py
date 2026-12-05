"""Brazilian icing sources and their comparison with the global GFS grids
(gfs.py).

Sources
- SIGMETs for severe icing in the five Brazilian FIRs (SBAZ Amazônica,
  SBBS Brasília, SBCW Curitiba, SBRE Recife, SBAO Atlântico), issued by
  DECEA's meteorological watch offices:
    * the REDEMET API (DECEA) when REDEMET_API_KEY is set in .env: full
      history (free key: https://api-redemet.decea.mil.br/cadastro-api/);
    * otherwise NOAA's international SIGMET feed, which relays the same
      messages but only keeps the last 30 days.
- GAMETs (REDEMET only): low-level area forecasts, which carry the
  moderate icing that SIGMETs don't. Kept as text; their areas ("S OF
  S20") are not turned into polygons.
- Pilot reports (AIREP/PIREP) over Brazil with an icing intensity (including
  "no icing"), from NOAA. Rare: most AIREPs NOAA receives from the region
  come from a few foreign airlines and carry no icing group.

Comparison, every 3 h (the GFS valid times), on the 0.25 deg grid:
- per SIGMET: the share of its volume (polygon x its flight levels) where
  the model has icing potential, supercooled liquid, or >= 0.1 g/kg of it;
- per FIR: the area where the model has supercooled liquid at any level,
  the area under SIGMETs, and how much the two overlap.
The model is not the truth; this shows where forecasters and the model
agree, not who is right. Pilot reports are the independent check.

FIR boundaries: data/reference/fir_boundaries.geojson, from the VATSIM
community's VAT-Spy data (CC BY-SA 4.0), close to but not the official AIP.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import time
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd
import requests

from aircraft_tracker.config import DATA_DIR, REFERENCE_DIR

from . import gfs
from .geometry import points_in_polygon
from .wx_sources import AwcClient, _iso

BR_FIRS = ["SBAZ", "SBBS", "SBCW", "SBRE", "SBAO"]
FIR_NAMES = {"SBAZ": "Amazônica", "SBBS": "Brasília", "SBCW": "Curitiba", "SBRE": "Recife", "SBAO": "Atlântico"}
BR_DIR = DATA_DIR / "brazil"
FIR_FILE = REFERENCE_DIR / "fir_boundaries.geojson"
REDEMET_URL = "https://api-redemet.decea.mil.br"
REDEMET_PAGE = 500
AWC_HISTORY_DAYS = 30
BR_BBOX = "-35,-75,8,-10"  # lat_min,lon_min,lat_max,lon_max for pilot reports
PIREP_WINDOW_H = 3
KM_PER_DEG = 111.32

log = logging.getLogger(__name__)


def redemet_key() -> Optional[str]:
    return os.getenv("REDEMET_API_KEY") or None


def _day_bounds(day: dt.date) -> tuple[float, float]:
    start = dt.datetime.combine(day, dt.time(), tzinfo=dt.timezone.utc).timestamp()
    return start, start + 86400


# ---------------------------------------------------------------- message text
_LAT = r"([NS])(\d{2})(\d{2})?"
_LON = r"([EW])(\d{3})(\d{2})?"


def _deg(hemi: str, d: str, m: Optional[str]) -> float:
    v = int(d) + (int(m) / 60 if m else 0)
    return -v if hemi in "SW" else v


def polygon_from_text(text: str) -> Optional[list[list[float]]]:
    """[[lon, lat], ...] from 'WI S2312 W04700 - S2400 W04800 - ...'."""
    m = re.search(r"\bWI\b(.*?)(?:\bFL\d|\bSFC\b|\bTOP\b|\bABV\b|\bBLW\b|\d{4,5}FT|\bSTNR\b|\bMOV\b|=|$)", text, re.S)
    if not m:
        return None
    pts = [[_deg(*lon), _deg(*lat)] for lat, lon in
           ((p[:3], p[3:]) for p in re.findall(_LAT + r"\s+" + _LON, m.group(1)))]
    return pts if len(pts) >= 3 else None


def levels_from_text(text: str) -> tuple[float, float]:
    """(base_ft, top_ft) from SIGMET/GAMET level groups."""
    t = text.upper()
    if m := re.search(r"\bFL(\d{3})/(\d{3})\b", t):
        return float(m.group(1)) * 100, float(m.group(2)) * 100
    if m := re.search(r"\b(?:SFC|0+FT)/FL(\d{3})\b", t):
        return 0.0, float(m.group(1)) * 100
    if m := re.search(r"\b(\d{4,5})(FT|M)/FL(\d{3})\b", t):
        base = float(m.group(1)) * (3.28084 if m.group(2) == "M" else 1)
        return base, float(m.group(3)) * 100
    if m := re.search(r"\bTOP (?:ABV )?FL(\d{3})\b", t):
        return 0.0, float(m.group(1)) * 100
    if m := re.search(r"\bABV FL(\d{3})\b", t):
        return float(m.group(1)) * 100, 60000.0
    if m := re.search(r"\bBLW FL(\d{3})\b", t):
        return 0.0, float(m.group(1)) * 100
    if m := re.search(r"\bFL(\d{3})\b", t):
        return float(m.group(1)) * 100, float(m.group(1)) * 100
    return 0.0, 60000.0


def _severity(text: str) -> str:
    m = re.search(r"\b(SEV|MOD|LGT|HVY)\s+ICE\b", text.upper())
    return m.group(1) if m else "SEV"


# ---------------------------------------------------------------- SIGMETs
def _awc_sigmets(day: dt.date) -> list[dict]:
    """Brazilian icing SIGMETs valid during the day, from NOAA's feed
    (queried hourly; a SIGMET that disappears early was cancelled)."""
    start, end = _day_bounds(day)
    now = time.time()
    client = AwcClient()
    seen: dict[tuple, dict] = {}
    t = start
    while t <= min(end, now):
        for s in client.get("isigmet", hazard="ice", date=_iso(dt.datetime.fromtimestamp(t, dt.timezone.utc))):
            if s.get("firId") not in BR_FIRS:
                continue
            key = (s["firId"], str(s.get("seriesId")), int(s["validTimeFrom"]))
            rec = seen.setdefault(key, {"raw": s, "last_seen": t})
            rec["last_seen"] = max(rec["last_seen"], t)
        t += 3600
    out = []
    for (fir, series, vfrom), rec in seen.items():
        s = rec["raw"]
        text = s.get("rawSigmet") or ""
        coords = s.get("coords") or []
        rings = coords if coords and isinstance(coords[0], list) else [coords]
        polys = [[[float(c["lon"]), float(c["lat"])] for c in ring] for ring in rings if len(ring) >= 3]
        if not polys and (p := polygon_from_text(text)):
            polys = [p]
        cancelled_by = rec["last_seen"] + 3600 if rec["last_seen"] + 3600 < min(end, now) else None
        valid_to = float(s["validTimeTo"])
        out.append({
            "source": "NOAA AWC (relays DECEA)", "fir": fir, "series": series,
            "severity": (s.get("qualifier") or _severity(text)).upper(),
            "base_ft": float(s.get("base") or 0), "top_ft": float(s.get("top") or 60000),
            "valid_from": float(vfrom), "valid_to": min(valid_to, cancelled_by) if cancelled_by else valid_to,
            "polygons": polys, "text": text.replace("\n", " "),
        })
    return out


def _redemet_get(path: str, **params) -> list[dict]:
    key = redemet_key()
    if not key:
        raise RuntimeError("REDEMET_API_KEY is not set")
    rows, page = [], 1
    session = requests.Session()
    while True:
        for attempt in range(4):
            resp = session.get(f"{REDEMET_URL}/{path}/", params={"api_key": key, "page_tam": REDEMET_PAGE,
                                                                  "page": page, **params}, timeout=60)
            if resp.status_code != 429:
                break
            time.sleep(30 * (attempt + 1))
        resp.raise_for_status()
        body = resp.json().get("data") or {}
        rows += body.get("data") or []
        if not body.get("next_page_url") or page >= (body.get("last_page") or 1):
            return rows
        page += 1


def _redemet_time(value: str) -> float:
    return dt.datetime.strptime(value[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()


def _redemet_sigmets(day: dt.date) -> list[dict]:
    """Brazilian icing SIGMETs valid during the day, from REDEMET."""
    start, end = _day_bounds(day)
    since = dt.datetime.fromtimestamp(start - 6 * 3600, dt.timezone.utc)  # issued the evening before
    until = dt.datetime.fromtimestamp(end - 60, dt.timezone.utc)
    rows = _redemet_get("mensagens/sigmet", pais="Brasil",
                        data_ini=since.strftime("%Y%m%d%H%M"), data_fim=until.strftime("%Y%m%d%H%M"))
    out, cancels = {}, []
    for r in rows:
        text = (r.get("mens") or "").replace("\n", " ")
        fir = r.get("id_fir") or text[:4]
        if fir not in BR_FIRS:
            continue
        if m := re.search(r"\bCNL SIGMET (\w+)\b", text):
            cancels.append((fir, m.group(1), _redemet_time(r["validade_inicial"])))
            continue
        if "ICE" not in text.upper():
            continue
        polys = []
        if r.get("lat_lon"):
            polys = [[[float(lon), float(lat)] for lat, lon in r["lat_lon"]]]
        elif p := polygon_from_text(text):
            polys = [p]
        base, top = levels_from_text(text)
        series = str(r.get("no_mens") or (re.search(r"SIGMET (\w+)", text) or [None, ""])[1])
        vfrom, vto = _redemet_time(r["validade_inicial"]), _redemet_time(r["validade_final"])
        out[(fir, series, vfrom)] = {
            "source": "REDEMET (DECEA)", "fir": fir, "series": series, "severity": _severity(text),
            "base_ft": base, "top_ft": top, "valid_from": vfrom, "valid_to": vto, "polygons": polys, "text": text,
        }
    for fir, series, t in cancels:
        for (f, s, vfrom), rec in out.items():
            if f == fir and s == series and vfrom <= t < rec["valid_to"]:
                rec["valid_to"] = t
    return [s for s in out.values() if s["valid_from"] < end and s["valid_to"] > start]


def _redemet_gamets(day: dt.date) -> list[dict]:
    start, end = _day_bounds(day)
    rows = _redemet_get("mensagens/gamet", pais="Brasil",
                        data_ini=day.strftime("%Y%m%d") + "0000", data_fim=day.strftime("%Y%m%d") + "2359")
    out = []
    for r in rows:
        text = (r.get("mens") or "").replace("\n", " ")
        icing = re.findall(r"\b((?:SEV|MOD|LGT)\s+ICE\b.*?)(?=\s+(?:SIG CLD|MT OBSC|TURB|ICE|CB|SECN|SIGWX|SFC VIS|"
                           r"MTW|PSYS|WIND/T|CLD|FZLVL|MNM QNH|SEA|VA)\s*:|=|$)", text)
        out.append({
            "fir": r.get("id_fir"), "valid_from": _redemet_time(r["validade_inicial"]),
            "valid_to": _redemet_time(r["validade_final"]), "icing": icing,
            "levels": [levels_from_text(i) for i in icing], "text": text,
        })
    return [g for g in out if g["valid_from"] < end and g["valid_to"] > start]


def _pireps(day: dt.date) -> list[dict]:
    """Pilot reports over Brazil with an icing group (icing or 'no icing')."""
    start, end = _day_bounds(day)
    if time.time() - start > 15 * 86400:
        return []
    client, out, t = AwcClient(), [], start
    while t < min(end, time.time()):
        t1 = min(t + PIREP_WINDOW_H * 3600, end)
        batch = client.get("pirep", bbox=BR_BBOX, age=round((t1 - t) / 3600, 4),
                           date=_iso(dt.datetime.fromtimestamp(t1, dt.timezone.utc)))
        out += [p for p in batch if p.get("icgInt1") and p.get("lat") is not None
                and in_brazil(np.array([p["lon"]]), np.array([p["lat"]]))[0]]
        t = t1
    return out


def in_brazil(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Points inside any Brazilian FIR."""
    inside = np.zeros(np.shape(lon), dtype=bool)
    for rings in fir_polygons().values():
        for r in rings:
            inside |= points_in_polygon(lon, lat, r)
    return inside


def fetch_day(day: dt.date, refresh: bool = False) -> dict:
    """Brazilian icing messages for one UTC day, cached in data/brazil/."""
    BR_DIR.mkdir(parents=True, exist_ok=True)
    path = BR_DIR / f"messages_{day.isoformat()}.json"
    start, end = _day_bounds(day)
    if path.exists() and not refresh:
        data = json.loads(path.read_text())
        if data.get("complete") or time.time() - data.get("fetched_at", 0) < 3600:
            if not (redemet_key() and data.get("sigmet_source") != "REDEMET"):
                return data
    data = {"day": day.isoformat(), "fetched_at": time.time(), "complete": time.time() >= end}
    if redemet_key():
        data["sigmets"], data["sigmet_source"] = _redemet_sigmets(day), "REDEMET"
        try:
            data["gamets"] = _redemet_gamets(day)
        except Exception:  # GAMETs are extra context; don't lose the SIGMETs over them
            log.exception("REDEMET GAMETs for %s failed", day)
            data["gamets"] = []
    elif time.time() - start <= AWC_HISTORY_DAYS * 86400:
        data["sigmets"], data["sigmet_source"], data["gamets"] = _awc_sigmets(day), "AWC", []
    else:
        log.warning("%s: older than NOAA's %d days and no REDEMET_API_KEY; no Brazilian SIGMETs",
                    day, AWC_HISTORY_DAYS)
        data["sigmets"], data["sigmet_source"], data["gamets"], data["complete"] = [], None, [], False
    data["pireps"] = _pireps(day)
    path.write_text(json.dumps(data))
    log.info("Brazil %s: %d icing SIGMET(s) (%s), %d GAMET(s), %d pilot report(s) with icing groups",
             day, len(data["sigmets"]), data["sigmet_source"], len(data["gamets"]), len(data["pireps"]))
    return data


# ---------------------------------------------------------------- grid helpers
@lru_cache(maxsize=1)
def fir_polygons() -> dict[str, list[np.ndarray]]:
    feats = json.loads(FIR_FILE.read_text())["features"]
    out = {}
    for f in feats:
        fid = f["properties"].get("id")
        if fid in BR_FIRS:
            g = f["geometry"]
            polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
            out[fid] = [np.array(p[0], dtype=float) for p in polys]
    return out


@lru_cache(maxsize=1)
def region_grid():
    """Rows/columns of the GFS grid covering the Brazilian FIRs, their
    lat/lon, cell areas (km2) and one mask per FIR."""
    rings = [r for rs in fir_polygons().values() for r in rs]
    lon_min = min(r[:, 0].min() for r in rings) - 0.5
    lon_max = max(r[:, 0].max() for r in rings) + 0.5
    lat_min = min(r[:, 1].min() for r in rings) - 0.5
    lat_max = max(r[:, 1].max() for r in rings) + 0.5
    lats, lons = gfs.grid_lat_lon()
    rows = np.where((lats >= lat_min) & (lats <= lat_max))[0]
    lon180 = np.where(lons >= 180, lons - 360, lons)
    cols = np.where((lon180 >= lon_min) & (lon180 <= lon_max))[0]
    cols = cols[np.argsort(lon180[cols])]
    LON, LAT = np.meshgrid(lon180[cols], lats[rows])
    area = (gfs.RES * KM_PER_DEG) ** 2 * np.cos(np.radians(LAT))
    masks = {}
    for fir, rs in fir_polygons().items():
        m = np.zeros(LAT.shape, dtype=bool)
        for r in rs:
            m |= points_in_polygon(LON.ravel(), LAT.ravel(), r).reshape(LAT.shape)
        masks[fir] = m
    return rows, cols, LAT, LON, area, masks


def _level_mask(base_ft: float, top_ft: float) -> np.ndarray:
    lm = (gfs.LEVELS_FT >= base_ft) & (gfs.LEVELS_FT <= top_ft)
    if not lm.any() and base_ft <= gfs.LEVELS_FT[-1] + 1500:  # thin layer between two levels
        lm[np.abs(gfs.LEVELS_FT - (base_ft + top_ft) / 2).argmin()] = True
    return lm


# ---------------------------------------------------------------- comparison
def compare_day(day: dt.date, data: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(per SIGMET x valid time, per FIR x valid time, pilot reports) tables."""
    grid = gfs.load_day(day)
    if grid is None:
        raise FileNotFoundError(f"no GFS icing grid for {day}; run gfs.build_day first")
    rows, cols, LAT, LON, area, masks = region_grid()
    br_mask = np.any(np.stack(list(masks.values())), axis=0)
    sig_rows, fir_rows = [], []
    sigmets = [s for s in data.get("sigmets", []) if s.get("polygons")]
    for k, t in enumerate(grid.times):
        C = grid.codes[k][:, rows][:, :, cols]  # level, lat, lon
        S = np.zeros(C.shape, dtype=bool)
        for s in sigmets:
            if not (s["valid_from"] <= t < s["valid_to"]):
                continue
            lm = _level_mask(s["base_ft"], s["top_ft"])
            pm = np.zeros(LAT.shape, dtype=bool)
            for p in s["polygons"]:
                pm |= points_in_polygon(LON.ravel(), LAT.ravel(), np.asarray(p)).reshape(LAT.shape)
            if not pm.any() or not lm.any():
                continue
            vol = pm[None] & lm[:, None, None]
            S |= vol
            w = np.broadcast_to(area, C.shape)[vol]
            c = C[vol]
            col_slw = np.any(vol & (C >= gfs.SLW), axis=0)
            sig_rows.append({
                "day": day.isoformat(), "time_utc": _iso(dt.datetime.fromtimestamp(t, dt.timezone.utc)),
                "fir": s["fir"], "series": s["series"], "severity": s["severity"],
                "base_ft": s["base_ft"], "top_ft": s["top_ft"],
                "valid": f"{_iso(dt.datetime.fromtimestamp(s['valid_from'], dt.timezone.utc))} / "
                         f"{_iso(dt.datetime.fromtimestamp(s['valid_to'], dt.timezone.utc))}",
                "area_km2": round(float(area[pm].sum())),
                "pct_potential": round(100 * w[c >= gfs.POTENTIAL].sum() / w.sum(), 1),
                "pct_slw": round(100 * w[c >= gfs.SLW].sum() / w.sum(), 1),
                "pct_slw_high": round(100 * w[c >= gfs.SLW_HIGH].sum() / w.sum(), 1),
                "pct_area_slw_any_level": round(100 * area[col_slw].sum() / area[pm].sum(), 1),
                "source": s["source"], "text": s["text"][:400],
            })
        S_col = S.any(axis=0)
        pot_col = (C >= gfs.POTENTIAL).any(axis=0)
        both_pot_col = (S & (C >= gfs.POTENTIAL)).any(axis=0)
        slw_col = (C >= gfs.SLW).any(axis=0)
        high_col = (C >= gfs.SLW_HIGH).any(axis=0)
        both_col = (S & (C >= gfs.SLW)).any(axis=0)
        high_in_sig = (S & (C >= gfs.SLW_HIGH)).any(axis=0)
        for fir, m in [*masks.items(), ("Brazil", br_mask)]:
            fir_rows.append({
                "day": day.isoformat(), "time_utc": _iso(dt.datetime.fromtimestamp(t, dt.timezone.utc)), "fir": fir,
                "fir_area_km2": round(float(area[m].sum())),
                "model_potential_km2": round(float(area[m & pot_col].sum())),
                "model_slw_km2": round(float(area[m & slw_col].sum())),
                "model_slw_high_km2": round(float(area[m & high_col].sum())),
                "sigmet_km2": round(float(area[m & S_col].sum())),
                "sigmet_with_model_potential_km2": round(float(area[m & both_pot_col].sum())),
                "sigmet_with_model_slw_km2": round(float(area[m & both_col].sum())),
                "model_slw_high_in_sigmet_km2": round(float(area[m & high_in_sig].sum())),
            })

    rep_rows = []
    for p in data.get("pireps", []):
        if p.get("lat") is None or not p.get("fltLvl"):
            continue
        code = int(gfs.at_points([float(p["obsTime"])], [p["lat"]], [p["lon"]], [p["fltLvl"] * 100])[0])
        rep_rows.append({
            "time_utc": _iso(dt.datetime.fromtimestamp(float(p["obsTime"]), dt.timezone.utc)),
            "lat": p["lat"], "lon": p["lon"], "fl": p["fltLvl"], "aircraft": p.get("acType"),
            "icing": " / ".join(x for x in (p.get("icgInt1"), p.get("icgInt2")) if x),
            "model_code": code, "model": gfs.CODE_LABELS.get(code, "none" if code == 0 else "n/a"),
            "raw": p.get("rawOb"),
        })
    return pd.DataFrame(sig_rows), pd.DataFrame(fir_rows), pd.DataFrame(rep_rows)


def update_day(day: dt.date, refresh: bool = False) -> dict:
    """GFS grids + Brazilian messages + comparison for one day."""
    gfs.build_day(day)
    data = fetch_day(day, refresh=refresh)
    if data.get("sigmet_source") is None:
        # No SIGMETs available (older than NOAA's 30 days, no REDEMET key): an empty
        # comparison would read as "no SIGMET anywhere", so write none.
        for name in ("sigmets", "firs", "reports"):
            (BR_DIR / f"compare_{name}_{day.isoformat()}.csv").unlink(missing_ok=True)
        log.warning("Brazil %s: no SIGMET source, comparison skipped (set REDEMET_API_KEY)", day)
        return {}
    sig, fir, rep = compare_day(day, data)
    for name, df in (("sigmets", sig), ("firs", fir), ("reports", rep)):
        df.to_csv(BR_DIR / f"compare_{name}_{day.isoformat()}.csv", index=False)
    log.info("Brazil comparison %s: %d SIGMET x time row(s), %d FIR x time row(s), %d report(s)",
             day, len(sig), len(fir), len(rep))
    return {"sigmets": sig, "firs": fir, "reports": rep}


def load_comparisons(kind: str, start: Optional[dt.date] = None) -> pd.DataFrame:
    frames = []
    for p in sorted(BR_DIR.glob(f"compare_{kind}_*.csv")):
        if start and p.stem[-10:] < start.isoformat():
            continue
        try:
            frames.append(pd.read_csv(p))
        except pd.errors.EmptyDataError:
            continue
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


AREA_COLUMNS = ["fir_area_km2", "model_potential_km2", "model_slw_km2", "model_slw_high_km2", "sigmet_km2",
                "sigmet_with_model_potential_km2", "sigmet_with_model_slw_km2", "model_slw_high_in_sigmet_km2"]


def fir_summary(firs: pd.DataFrame) -> pd.DataFrame:
    """Per FIR, time-averaged areas and overlap shares."""
    if firs.empty:
        return firs
    g = firs.groupby("fir").agg(
        snapshots=("time_utc", "nunique"),
        **{c: (c, "mean") for c in AREA_COLUMNS},
        sigmet_snapshots=("sigmet_km2", lambda s: int((s > 0).sum())),
    )
    out = pd.DataFrame({
        "snapshots": g["snapshots"],
        "with_sigmet": g["sigmet_snapshots"],
        "model_potential_pct_of_fir": 100 * g["model_potential_km2"] / g["fir_area_km2"],
        "model_slw_pct_of_fir": 100 * g["model_slw_km2"] / g["fir_area_km2"],
        "model_slw_high_pct_of_fir": 100 * g["model_slw_high_km2"] / g["fir_area_km2"],
        "sigmet_pct_of_fir": 100 * g["sigmet_km2"] / g["fir_area_km2"],
        "sigmet_area_with_model_potential_pct":
            100 * g["sigmet_with_model_potential_km2"] / g["sigmet_km2"].replace(0, np.nan),
        "sigmet_area_with_model_slw_pct": 100 * g["sigmet_with_model_slw_km2"] / g["sigmet_km2"].replace(0, np.nan),
        "model_slw_high_under_sigmet_pct": 100 * g["model_slw_high_in_sigmet_km2"] / g["model_slw_high_km2"].replace(0, np.nan),
    }).round(1)
    order = [f for f in [*BR_FIRS, "Brazil"] if f in out.index]
    return out.loc[order].reset_index()


def point_profile(when: dt.datetime, lat: float, lon: float) -> pd.DataFrame:
    """Full GFS profile (T, RH, cloud water) at a point, nearest 3-hourly time."""
    when = when.astimezone(dt.timezone.utc)
    stamp = round(when.timestamp() / 10800) * 10800
    valid = dt.datetime.fromtimestamp(stamp, dt.timezone.utc)
    fields = gfs.fetch_fields(valid.date(), valid.hour)
    i, j = gfs.grid_index(lat, lon)
    codes = gfs.icing_codes(fields)[:, i, j]
    return pd.DataFrame({
        "valid_utc": valid.isoformat(timespec="minutes"),
        "level_hpa": gfs.LEVELS_HPA,
        "pressure_alt_ft": np.round(gfs.LEVELS_FT, -1).astype(int),
        "temp_c": np.round(fields["TMP"][:, i, j] - 273.15, 1),
        "rh_pct": np.round(fields["RH"][:, i, j]).astype(int),
        "cloud_water_g_kg": np.round(fields["CLMR"][:, i, j] * 1000, 3),
        "model": [gfs.CODE_LABELS.get(int(c), "none") for c in codes],
    })


def sigmets_at(data: dict, when: dt.datetime, lat: float, lon: float) -> list[dict]:
    """SIGMETs valid at a time whose polygon contains the point."""
    t = when.timestamp()
    out = []
    for s in data.get("sigmets", []):
        if s["valid_from"] <= t < s["valid_to"] and any(
                points_in_polygon(np.array([lon]), np.array([lat]), np.asarray(p))[0] for p in s["polygons"]):
            out.append(s)
    return out
