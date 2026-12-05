"""Long-term icing record: G-AIRMET verification against PIREPs over years,
following NOAA Technical Memorandum OAR GSD-50 (Wandishin & Etherton 2013):

- G-AIRMETs: the regular issuances (03, 09, 15, 21 UTC cycles, issued at
  hh:45 the hour before; amendments and outlooks excluded), every forecast
  lead 0-12 h. A G-AIRMET forecasts moderate-or-greater (MOG) icing.
- PIREPs over the contiguous US within [-30, +30) minutes of a valid time.
- MOG = light-moderate or worse, as in GSD-50's Table 2.2 mapping.
- Contingency per forecast: hit = MOG report inside; miss = MOG outside;
  false alarm = lighter-than-MOG or no-icing report inside; correct no =
  lighter/no-icing outside. "Inside" = within the polygon and its altitude
  band (overlapping the reported icing layer or flight level).
- POD = hits / (hits + misses); POFD = FA / (FA + CN); PSS = POD - POFD.

Data come from the Iowa Environmental Mesonet (IEM) archives: PIREPs
(parsed icing field) back to before 2016, and the AWC G-AIRMET XML (product
GMTICE) from its start in March 2021. Both are cached per month under
data/history/ so the backfill can be interrupted and resumed.

Freezing-level bases ("FZL", ~60 % of icing G-AIRMETs) are resolved with
the freezing-level contours issued in the same G-AIRMET product: the height
at a point is interpolated between the two nearest contours of different
height, weighted by inverse distance. Where no contour is available the
volume starts at the surface and reports with a positive outside air
temperature are counted as below it.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import logging
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

from aircraft_tracker.config import DATA_DIR

from .geometry import points_in_polygon, polygon_bbox

HISTORY_DIR = DATA_DIR / "history"
PIREP_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/pireps.py"
AFOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"
GAIRMET_ARCHIVE_START = dt.date(2021, 3, 3)
US_DOMAIN = (24.0, -126.0, 50.0, -66.0)
WINDOW_S = 30 * 60  # GSD-50: PIREPs within [-30, +30) min of the valid time
# GSD-50 Table 2.2 maps PIREP "Light-Mod" to the Moderate category (G-AIRMET: Y),
# "Trace-Light"/"Light" to Light (N): MOG = light-moderate or worse.
MOG_RANK = 3
REGULAR_ISSUE_HOURS = {2, 8, 14, 20}  # issued hh:45 for the 03/09/15/21 UTC cycles
REQUEST_PAUSE_S = 2.0
GRID_DEG = 1.0
LEVELS_FT = np.arange(1000, 30001, 1000)  # GSD-50's verification range

NS = {
    "gml": "http://www.opengis.net/gml/3.2",
    "aixm": "http://www.aixm.aero/schema/5.1.1",
    "xlink": "http://www.w3.org/1999/xlink",
    "u": "http://nws.weather.gov/schemas/USWX/1.0",
}

log = logging.getLogger(__name__)
_session = requests.Session()


def _get(url: str, params: dict, timeout: int = 600) -> requests.Response:
    for attempt in range(4):
        try:
            resp = _session.get(url, params=params, timeout=timeout)
            if resp.status_code < 500:
                resp.raise_for_status()
                time.sleep(REQUEST_PAUSE_S)
                return resp
        except requests.RequestException as exc:
            if attempt == 3:
                raise
            log.warning("IEM request failed (%s); retrying", exc)
        time.sleep(30 * (attempt + 1))
    resp.raise_for_status()
    return resp


def _months(start: dt.date, end: dt.date) -> list[dt.date]:
    out, d = [], start.replace(day=1)
    while d <= end:
        out.append(d)
        d = (d + dt.timedelta(days=32)).replace(day=1)
    return out


def _month_end(m: dt.date) -> dt.date:
    return (m + dt.timedelta(days=32)).replace(day=1)


# ------------------------------------------------------------------ PIREPs
INTENSITY_SINGLE = [
    (re.compile(r"\b(SEV|SEVERE|HVY|HEAVY|EXTRM|EXTREME)\b"), 6),
    (re.compile(r"\b(MOD|MDT|MODERATE)\b"), 4),
    (re.compile(r"\b(LGT|LT|LIGHT|LGHT)\b"), 2),
    (re.compile(r"\b(TRACE|TRC|TR)\b"), 1),
]
LGT_MOD = re.compile(r"\b(LGT|LT|LIGHT)\s*-\s*(MOD|MDT)")
MOD_SEV = re.compile(r"\b(MOD|MDT)\s*-\s*(SEV|HVY)")
NEG = re.compile(r"\b(NEG|NEGATIVE|NONE|NIL)")
IC_SEGMENT = re.compile(r"/IC([^/]*)")
LAYER = re.compile(r"\b(\d{3})\s*-\s*(\d{3})\b")
TEMP = re.compile(r"/TA\s*(M|-)?(\d{1,2})\b")


def icing_rank(text: str) -> Optional[int]:
    """0 = no icing, 1 trace, 2 light, 3 light-moderate, 4 moderate,
    5 moderate-severe, 6 severe; None if not interpretable."""
    t = (text or "").upper()
    if not t or t == "NONE":
        return None
    if LGT_MOD.search(t):
        return 3
    if MOD_SEV.search(t):
        return 5
    ranks = [r for pat, r in INTENSITY_SINGLE if pat.search(t)]
    if ranks:
        return max(ranks)
    if NEG.search(t):
        return 0
    return None


def _parse_pireps(csv_text: str) -> pd.DataFrame:
    # Parse line by line: a stray quote in one free-text report must not
    # swallow the rest of the file (as it does with a single read_csv).
    lines = csv_text.splitlines()
    if not lines:
        return pd.DataFrame()
    header = next(csv.reader([lines[0]]))
    rows, bad = [], 0
    for line in lines[1:]:
        try:
            fields = next(csv.reader([line]))
        except (csv.Error, StopIteration):
            bad += 1
            continue
        if len(fields) == len(header):
            rows.append(fields)
        else:
            bad += 1
    if bad:
        log.debug("Skipped %d malformed PIREP line(s)", bad)
    df = pd.DataFrame(rows, columns=header)
    if df.empty or "ICING" not in df:
        return pd.DataFrame()
    df = df[df["ICING"].str.upper().ne("NONE") & df["ICING"].ne("")]
    rank = df["ICING"].map(icing_rank)
    df = df.assign(rank=rank)[rank.notna()]
    seg = df["REPORT"].str.extract(IC_SEGMENT, expand=False).fillna("")
    layer = seg.str.extract(LAYER).astype(float) * 100
    fl = pd.to_numeric(df["FL"], errors="coerce")
    temp = df["REPORT"].str.extract(TEMP)
    temp_c = pd.to_numeric(temp[1], errors="coerce") * np.where(temp[0].notna(), -1, 1)
    out = pd.DataFrame({
        "time": pd.to_datetime(df["VALID"], format="%Y%m%d%H%M", utc=True),
        "lat": pd.to_numeric(df["LAT"], errors="coerce"),
        "lon": pd.to_numeric(df["LON"], errors="coerce"),
        "lo_ft": layer[[0, 1]].min(axis=1).fillna(fl),
        "hi_ft": layer[[0, 1]].max(axis=1).fillna(fl),
        "rank": df["rank"].astype(int),
        "temp_c": temp_c,
        "aircraft": df["AIRCRAFT"],
        "icing": df["ICING"],
    })
    return out.dropna(subset=["lat", "lon", "lo_ft"]).drop_duplicates(["time", "lat", "lon", "lo_ft", "icing"])


def fetch_pireps_month(month: dt.date, refresh: bool = False) -> Path:
    """Icing-relevant PIREPs (any icing field, incl. NEG) for one month."""
    path = HISTORY_DIR / "pireps" / f"pireps_{month:%Y-%m}.parquet"
    if path.exists() and not refresh:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    resp = _get(PIREP_URL, {"sts": f"{month:%Y-%m-%d}T00:00Z", "ets": f"{_month_end(month):%Y-%m-%d}T00:00Z",
                            "fmt": "csv"})
    df = _parse_pireps(resp.text)
    df.to_parquet(path, index=False)
    log.info("PIREPs %s: %d icing-relevant report(s)", f"{month:%Y-%m}", len(df))
    return path


# ------------------------------------------------------------------ G-AIRMETs
def _num(el: Optional[ET.Element]) -> Optional[float]:
    try:
        return float(el.text) if el is not None and el.text else None
    except ValueError:
        return None


def parse_gairmet_xml(xml_text: str) -> tuple[list[dict], list[dict]]:
    """(icing records, freezing-level contours) of one G-AIRMET product;
    outlooks and cancelled records dropped."""
    root = ET.fromstring(xml_text)
    issue = root.find(".//gml:TimeInstant[@gml:id='G-AIRMETISSUETIME']/gml:timePosition", NS)
    if issue is None:
        return [], []
    issue_time = pd.Timestamp(issue.text)
    rows, contours = [], []
    for rec in root.iter(f"{{{NS['u']}}}US-AIRMETRecord"):
        hz = rec.find("u:hazardType", NS)
        title = hz.get(f"{{{NS['xlink']}}}title") if hz is not None else None
        if title == "FreezingLevel":
            valid = rec.find("u:recordValidTime//gml:timePosition", NS)
            pos = rec.find(".//gml:posList", NS)
            level = _num(rec.find(".//aixm:lowerLimit", NS))
            if level is None:
                level = _num(rec.find(".//aixm:upperLimit", NS))
            ref = (rec.findtext(".//aixm:lowerLimitReference", "", NS) or "").strip()
            if ref == "SFC":
                level = 0.0
            if valid is not None and pos is not None and pos.text and level is not None:
                vals = [float(v) for v in pos.text.split()]
                contours.append({"issue_time": issue_time, "valid_time": pd.Timestamp(valid.text), "level_ft": level,
                                 "lons": [round(v, 4) for v in vals[1::2]], "lats": [round(v, 4) for v in vals[0::2]]})
            continue
        if title != "Icing":
            continue
        if (rec.findtext("u:isOutlook", "", NS) or "").strip().lower() == "true":
            continue
        status = rec.find("u:airmetRecordStatus", NS)
        if status is not None and status.get(f"{{{NS['xlink']}}}title", "Normal") != "Normal":
            continue
        valid = rec.find("u:recordValidTime//gml:timePosition", NS)
        pos = rec.find(".//gml:posList", NS)
        if valid is None or pos is None or not pos.text:
            continue
        vals = [float(v) for v in pos.text.split()]
        ring = np.array(list(zip(vals[1::2], vals[0::2])))  # (lon, lat)
        if len(ring) < 3:
            continue
        icing = rec.find("u:icing/u:AirmetIcing", NS)
        upper = _num(icing.find(".//aixm:upperLimit", NS)) if icing is not None else None
        lower = _num(icing.find(".//aixm:lowerLimit", NS)) if icing is not None else None
        fzl_lower = icing is not None and (icing.findtext("u:freezingLevelLowerLimit", "", NS) or "").strip() == "true"
        sev = icing.find("u:icingRangeStart", NS) if icing is not None else None
        rows.append({
            "issue_time": issue_time,
            "valid_time": pd.Timestamp(valid.text),
            "upper_ft": upper if upper is not None else 45000.0,
            "lower_ft": lower if lower is not None else 0.0,
            "fzl_lower": bool(fzl_lower or lower is None),
            "severity": sev.get(f"{{{NS['xlink']}}}title") if sev is not None else None,
            "lons": ring[:, 0].round(4).tolist(),
            "lats": ring[:, 1].round(4).tolist(),
        })
    return rows, contours


def fetch_gairmets_month(month: dt.date, refresh: bool = False) -> Path:
    path = HISTORY_DIR / "gairmets" / f"gairmet_ice_{month:%Y-%m}.parquet"
    fzl_path = HISTORY_DIR / "gairmets" / f"gairmet_fzl_{month:%Y-%m}.parquet"
    if path.exists() and fzl_path.exists() and not refresh:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    start = max(month, GAIRMET_ARCHIVE_START)
    rows, contours = [], []
    # A month of GMTICE is ~150 products; fetch in ~10-day chunks to keep responses small.
    d = start
    while d < _month_end(month):
        e = min(d + dt.timedelta(days=10), _month_end(month))
        resp = _get(AFOS_URL, {"pil": "GMTICE", "sdate": f"{d:%Y-%m-%d}", "edate": f"{e:%Y-%m-%d}",
                               "fmt": "text", "limit": 9999})
        for chunk in resp.text.split("<?xml")[1:]:
            end = chunk.find("</G-AIRMET>")
            if end < 0:
                continue
            try:
                r, c = parse_gairmet_xml("<?xml" + chunk[:end + len("</G-AIRMET>")])
                rows += r
                contours += c
            except ET.ParseError:
                log.debug("Unparseable G-AIRMET product skipped")
        d = e
    df = pd.DataFrame(rows)
    if len(df):  # the same product can appear twice in the archive
        df["shape_key"] = df["lons"].map(lambda v: round(sum(v), 3)) + df["lats"].map(lambda v: round(sum(v), 3))
        df = df.drop_duplicates(["issue_time", "valid_time", "upper_ft", "lower_ft", "shape_key"]).drop(columns="shape_key")
    fzl = pd.DataFrame(contours)
    if len(fzl):
        fzl["shape_key"] = fzl["lons"].map(lambda v: round(sum(v), 3)) + fzl["lats"].map(lambda v: round(sum(v), 3))
        fzl = fzl.drop_duplicates(["issue_time", "valid_time", "level_ft", "shape_key"]).drop(columns="shape_key")
    fzl.to_parquet(fzl_path, index=False)
    df.to_parquet(path, index=False)
    log.info("G-AIRMET icing %s: %d record(s) from %d issuance(s)", f"{month:%Y-%m}", len(df),
             df["issue_time"].nunique() if len(df) else 0)
    return path


def backfill(start: dt.date, end: dt.date, refresh: bool = False) -> None:
    for m in _months(start, end):
        fetch_pireps_month(m, refresh=refresh)
        if _month_end(m) > GAIRMET_ARCHIVE_START:
            fetch_gairmets_month(m, refresh=refresh)


# ------------------------------------------------------------------ verification
def _regular(g: pd.DataFrame) -> pd.DataFrame:
    """Regular issuances only, with cycle time and lead in hours."""
    it = g["issue_time"]
    g = g[(it.dt.minute == 45) & it.dt.hour.isin(REGULAR_ISSUE_HOURS)].copy()
    g["cycle"] = g["issue_time"] + pd.Timedelta(minutes=15)
    g["lead_h"] = ((g["valid_time"] - g["cycle"]).dt.total_seconds() / 3600).round().astype(int)
    return g[g["lead_h"].between(0, 12)]


def _polyline_distances(lat: np.ndarray, lon: np.ndarray, lats: list, lons: list) -> np.ndarray:
    """Approximate distance (km) from each point to a polyline."""
    k = 111.2
    c = np.cos(np.radians(np.mean(lats)))
    px, py = lon * c * k, lat * k
    sx, sy = np.asarray(lons) * c * k, np.asarray(lats) * k
    if len(sx) == 1:
        return np.hypot(px - sx[0], py - sy[0])
    ax, ay, bx, by = sx[:-1], sy[:-1], sx[1:], sy[1:]
    dx, dy = bx - ax, by - ay
    seg2 = np.where(dx * dx + dy * dy == 0, 1e-9, dx * dx + dy * dy)
    t = np.clip(((px[:, None] - ax) * dx + (py[:, None] - ay) * dy) / seg2, 0, 1)
    return np.hypot(px[:, None] - (ax + t * dx), py[:, None] - (ay + t * dy)).min(axis=1)


def freezing_level(lat: np.ndarray, lon: np.ndarray, contours: pd.DataFrame) -> np.ndarray:
    """Freezing-level height (ft) at points, interpolated between the two
    nearest contours of different height (inverse distance); NaN if none."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    if contours is None or contours.empty or lat.size == 0:
        return np.full(lat.size, np.nan)
    levels = contours["level_ft"].to_numpy()
    dist = np.column_stack([_polyline_distances(lat, lon, r.lats, r.lons) for r in contours.itertuples()])
    i1 = dist.argmin(axis=1)
    rows = np.arange(lat.size)
    d1, l1 = dist[rows, i1], levels[i1]
    other = np.where(levels[None, :] != l1[:, None], dist, np.inf)
    i2 = other.argmin(axis=1)
    d2, l2 = other[rows, i2], levels[i2]
    out = np.where(np.isfinite(d2), (l1 * d2 + l2 * d1) / np.maximum(d1 + d2, 1e-9), l1)
    return np.clip(out, 0, None)


def _grid():
    lat0, lon0, lat1, lon1 = US_DOMAIN
    glat, glon = np.meshgrid(np.arange(lat0 + GRID_DEG / 2, lat1, GRID_DEG),
                             np.arange(lon0 + GRID_DEG / 2, lon1, GRID_DEG), indexing="ij")
    return glat.ravel(), glon.ravel()


def verify_month(month: dt.date) -> pd.DataFrame:
    """Contingency counts per (cycle, lead) for one month, plus forecast
    volume (% of the US airspace 1,000-30,000 ft inside the G-AIRMETs)."""
    gpath = HISTORY_DIR / "gairmets" / f"gairmet_ice_{month:%Y-%m}.parquet"
    ppath = HISTORY_DIR / "pireps" / f"pireps_{month:%Y-%m}.parquet"
    if not gpath.exists() or not ppath.exists():
        return pd.DataFrame()
    g = pd.read_parquet(gpath)
    p = pd.read_parquet(ppath)
    if g.empty or p.empty:
        return pd.DataFrame()
    fpath = HISTORY_DIR / "gairmets" / f"gairmet_fzl_{month:%Y-%m}.parquet"
    fzl = pd.read_parquet(fpath) if fpath.exists() else pd.DataFrame(columns=["issue_time", "valid_time"])
    fzl_groups = {k: v for k, v in fzl.groupby(["issue_time", "valid_time"])} if len(fzl) else {}
    g = _regular(g)
    lat0, lon0, lat1, lon1 = US_DOMAIN
    p = p[p["lat"].between(lat0, lat1) & p["lon"].between(lon0, lon1)].sort_values("time").reset_index(drop=True)
    pt = ((p["time"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()  # unit-agnostic
    glat, glon = _grid()
    rows = []
    for (cycle, lead, valid), recs in g.groupby(["cycle", "lead_h", "valid_time"]):
        v = int(valid.timestamp())
        sl = slice(np.searchsorted(pt, v - WINDOW_S, "left"), np.searchsorted(pt, v + WINDOW_S, "left"))
        sub = p.iloc[sl]
        inside = np.zeros(len(sub), dtype=bool)
        vol = np.zeros((glat.size, LEVELS_FT.size), dtype=bool)
        contours = fzl_groups.get((recs["issue_time"].iloc[0], valid))
        need_fzl = recs["fzl_lower"].any()
        fzl_pts = freezing_level(sub["lat"], sub["lon"], contours) if need_fzl else None
        fzl_grid = freezing_level(glat, glon, contours) if need_fzl else None
        for r in recs.itertuples():
            poly = np.column_stack([r.lons, r.lats])
            x0, y0, x1, y1 = polygon_bbox(poly)
            if len(sub):
                lo, hi = sub["lo_ft"].to_numpy(), sub["hi_ft"].to_numpy()
                lower = np.where(np.isnan(fzl_pts), r.lower_ft, fzl_pts) if r.fzl_lower else r.lower_ft
                band = (lo <= r.upper_ft) & (hi >= lower)
                if r.fzl_lower:
                    band &= ~(sub["temp_c"].to_numpy() > 0)  # warm report: below the freezing-level base
                cand = band & ~inside & sub["lat"].between(y0, y1).to_numpy() & sub["lon"].between(x0, x1).to_numpy()
                if cand.any():
                    idx = np.flatnonzero(cand)
                    inside[idx[points_in_polygon(sub["lon"].to_numpy()[idx], sub["lat"].to_numpy()[idx], poly)]] = True
            in_area = points_in_polygon(glon, glat, poly)
            lower_g = np.where(np.isnan(fzl_grid), r.lower_ft, fzl_grid) if r.fzl_lower else np.full(glat.size, r.lower_ft)
            vol |= in_area[:, None] & (LEVELS_FT[None, :] >= lower_g[:, None]) & (LEVELS_FT[None, :] <= r.upper_ft)
        mog = (sub["rank"] >= MOG_RANK).to_numpy()
        rows.append({
            "cycle": cycle, "lead_h": lead, "valid_time": valid,
            "hits": int((mog & inside).sum()), "misses": int((mog & ~inside).sum()),
            "false_alarms": int((~mog & inside).sum()), "correct_no": int((~mog & ~inside).sum()),
            "n_areas": len(recs), "volume_pct": round(100 * vol.mean(), 3),
        })
    return pd.DataFrame(rows)


def _verify_and_cache(month: dt.date) -> int:
    res = verify_month(month)
    path = HISTORY_DIR / "verified" / f"{month:%Y-%m}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(path, index=False)
    log.info("Verified %s: %d forecast(s)", f"{month:%Y-%m}", len(res))
    return len(res)


def verify_all(start: dt.date, end: dt.date, refresh: bool = False, workers: int = 1) -> pd.DataFrame:
    """Score every month whose G-AIRMETs and PIREPs are downloaded (cached per
    month under data/history/verified/, so runs can overlap a backfill), then
    combine them into data/history/gairmet_verification.parquet."""
    this_month = dt.date.today().replace(day=1)
    todo = []
    for m in _months(max(start, GAIRMET_ARCHIVE_START.replace(day=1)), end):
        ready = all((HISTORY_DIR / sub / f"{pre}_{m:%Y-%m}.parquet").exists()
                    for sub, pre in (("gairmets", "gairmet_ice"), ("gairmets", "gairmet_fzl"), ("pireps", "pireps")))
        done = (HISTORY_DIR / "verified" / f"{m:%Y-%m}.parquet").exists()
        if ready and (refresh or not done or m >= this_month):
            todo.append(m)
    if workers > 1 and len(todo) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_verify_and_cache, todo))
    else:
        for m in todo:
            _verify_and_cache(m)
    frames = [pd.read_parquet(f) for f in sorted((HISTORY_DIR / "verified").glob("*.parquet"))]
    frames = [f for f in frames if len(f)]
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(result):
        for col in ("cycle", "valid_time"):  # month files can differ in timestamp resolution
            result[col] = pd.to_datetime(result[col], utc=True).astype("datetime64[ns, UTC]")
        result = result.sort_values(["cycle", "lead_h"]).reset_index(drop=True)
        result.to_parquet(HISTORY_DIR / "gairmet_verification.parquet", index=False)
    return result


def pirep_climatology(start: dt.date, end: dt.date) -> pd.DataFrame:
    """Monthly counts of icing-relevant PIREPs over the US, by intensity class."""
    rows = []
    for m in _months(start, end):
        path = HISTORY_DIR / "pireps" / f"pireps_{m:%Y-%m}.parquet"
        if not path.exists():
            continue
        p = pd.read_parquet(path)
        lat0, lon0, lat1, lon1 = US_DOMAIN
        p = p[p["lat"].between(lat0, lat1) & p["lon"].between(lon0, lon1)]
        rows.append({
            "month": f"{m:%Y-%m}", "reports": len(p), "no_icing": int((p["rank"] == 0).sum()),
            "trace_light": int(p["rank"].between(1, MOG_RANK - 1).sum()), "mog": int((p["rank"] >= MOG_RANK).sum()),
            "severe": int((p["rank"] >= 6).sum()), "median_alt_ft": float(p["lo_ft"].median()) if len(p) else np.nan,
        })
    return pd.DataFrame(rows)


def scores(counts: pd.DataFrame) -> pd.DataFrame:
    out = counts.copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        out["POD"] = out["hits"] / (out["hits"] + out["misses"]).replace(0, np.nan)
        out["POFD"] = out["false_alarms"] / (out["false_alarms"] + out["correct_no"]).replace(0, np.nan)
    out["PSS"] = out["POD"] - out["POFD"]
    return out


# ------------------------------------------------------------------ summaries for the panels
GSD50_REFERENCE = {  # NOAA TM OAR GSD-50 (Jan-Mar 2013), G-AIRMET vs PIREPs, section 5 / Fig. 5.17
    0: {"POD": 0.60, "POFD": 0.40},
    12: {"POD": 0.50},
}


def load_history() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(verification per forecast, PIREP climatology per month); empty if not built."""
    vpath = HISTORY_DIR / "gairmet_verification.parquet"
    cpath = HISTORY_DIR / "pirep_icing_climatology_monthly.csv"
    v = pd.read_parquet(vpath) if vpath.exists() else pd.DataFrame()
    if len(v):
        v["year"] = v["cycle"].dt.year
        v["month"] = v["cycle"].dt.strftime("%Y-%m")
        v["jfm"] = v["cycle"].dt.month.isin([1, 2, 3])
    c = pd.read_csv(cpath) if cpath.exists() else pd.DataFrame()
    return v, c


def summarize(v: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    counts = ["hits", "misses", "false_alarms", "correct_no"]
    t = v.groupby(by)[counts].sum().pipe(scores)
    t["volume_pct"] = v.groupby(by)["volume_pct"].mean()
    t["forecasts"] = v.groupby(by).size()
    return t.reset_index()
