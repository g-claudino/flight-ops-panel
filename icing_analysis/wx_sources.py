"""Icing evidence from NOAA's Aviation Weather Center API
(https://aviationweather.gov/data/api/), cached per day under
data/icing_wx/ because the API only keeps ~15 days.

- International SIGMETs (global): severe icing areas, with base/top.
- US SIGMETs/AIRMETs and G-AIRMETs (US only): icing areas.
- PIREPs/AIREPs: pilot reports of icing at a point, time and level
  (mostly North America; airline AIREPs elsewhere rarely report icing).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import requests

from aircraft_tracker.config import DATA_DIR

API_URL = "https://aviationweather.gov/api/data"
WX_DIR = DATA_DIR / "icing_wx"
RETENTION = dt.timedelta(days=15)
CACHE_FRESH_FOR = dt.timedelta(hours=1)  # an incomplete (current) day is re-fetched after this
MAX_ENTRIES = 400
REQUEST_PAUSE_S = 0.7  # NOAA allows 100 requests/minute
SIGMET_QUERY_STEP = dt.timedelta(hours=1)
GAIRMET_STEP_HOURS = 3
GAIRMET_HALF_WINDOW_S = 90 * 60  # each G-AIRMET snapshot represents +-1.5 h
PIREP_WINDOW = dt.timedelta(hours=3)
PIREP_MIN_WINDOW = dt.timedelta(minutes=5)
NO_ICING = {"", "NEG", "NEGCLR", "NONE"}
US_BBOX = "24,-126,50,-66"  # lat_min,lon_min,lat_max,lon_max: contiguous US

SEVERITY_RANK = {"TRC": 1, "LGT": 2, "LGT-MOD": 3, "MOD": 4, "MOD-SEV": 5, "SEV": 6, "HVY": 6, "EXTRM": 6}

log = logging.getLogger(__name__)


@dataclass
class Advisory:
    """An icing area valid over a time window and altitude band."""
    source: str
    advisory_id: str
    severity: str
    base_ft: float
    top_ft: float
    valid_from: float
    valid_to: float
    polygon: np.ndarray  # (N, 2) lon, lat
    text: str = ""


class AwcClient:
    def __init__(self, timeout: float = 30.0):
        self.session = requests.Session()
        self.timeout = timeout

    def get(self, endpoint: str, **params) -> list[dict]:
        for attempt in range(4):  # NOAA returns the odd 502/503
            try:
                resp = self.session.get(f"{API_URL}/{endpoint}", params={"format": "json", **params},
                                        timeout=self.timeout)
            except requests.ConnectionError:
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
                continue
            time.sleep(REQUEST_PAUSE_S)
            if resp.status_code < 500 or attempt == 3:
                break
            time.sleep(10 * (attempt + 1))
        if resp.status_code == 204:
            return []
        resp.raise_for_status()
        return resp.json() or []


def _iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dedupe(records: list[dict], keys: tuple[str, ...]) -> list[dict]:
    seen = {}
    for r in records:
        seen[tuple(str(r.get(k)) for k in keys)] = r
    return list(seen.values())


def _fetch_pireps(client: AwcClient, start: dt.datetime, end: dt.datetime,
                  bbox: str = "-90,-180,90,180", inten: Optional[str] = "lgt") -> list[dict]:
    """PIREPs in (start, end], splitting the window while a response hits the cap.

    inten="lgt" keeps only reports with at least light icing or turbulence
    (~5 % of all PIREPs/AIREPs; trace-only icing reports are dropped).
    inten=None returns every report, which is needed to find the "negative"
    (no icing) reports used to verify icing forecasts."""
    hours = (end - start).total_seconds() / 3600
    params = {"bbox": bbox, "age": round(hours, 4), "date": _iso(end)}
    if inten:
        params["inten"] = inten
    records = client.get("pirep", **params)
    if len(records) >= MAX_ENTRIES and end - start > PIREP_MIN_WINDOW:
        mid = start + (end - start) / 2
        return (_fetch_pireps(client, start, mid, bbox, inten) + _fetch_pireps(client, mid, end, bbox, inten))
    if len(records) >= MAX_ENTRIES:
        log.warning("PIREP window ending %s hit the %d cap; some reports may be missing", end, MAX_ENTRIES)
    return records


def _has_icing(pirep: dict) -> bool:
    return any((pirep.get(k) or "").upper() not in NO_ICING for k in ("icgInt1", "icgInt2"))


def _is_negative(pirep: dict) -> bool:
    """Explicit "no icing" report (icing field present and NEG)."""
    return (pirep.get("icgInt1") or "").upper().startswith("NEG") and not _has_icing(pirep)


def _fetch_negative_pireps(client: AwcClient, start: dt.datetime, end: dt.datetime) -> tuple[list[dict], int]:
    """All "no icing" PIREPs over the contiguous US (where G-AIRMETs apply)."""
    found, scanned, t = [], 0, start
    while t < end:
        window_end = min(t + PIREP_WINDOW, end)
        batch = _fetch_pireps(client, t, window_end, bbox=US_BBOX, inten=None)
        scanned += len(batch)
        found += [p for p in batch if _is_negative(p)]
        t = window_end
    return _dedupe(found, ("obsTime", "lat", "lon", "fltLvl", "rawOb")), scanned


def fetch_day(day: dt.date, refresh: bool = False) -> dict:
    """Raw icing-related records covering `day` (UTC), from cache or the API."""
    WX_DIR.mkdir(parents=True, exist_ok=True)
    cache = WX_DIR / f"icing_wx_{day.isoformat()}.json"
    start = dt.datetime.combine(day, dt.time(), tzinfo=dt.timezone.utc)
    now = dt.datetime.now(dt.timezone.utc)
    end = min(start + dt.timedelta(days=1), now)

    if cache.exists() and not refresh:
        data = json.loads(cache.read_text())
        fetched_at = dt.datetime.fromisoformat(data.get("fetched_at", "1970-01-01T00:00:00Z").replace("Z", "+00:00"))
        if data.get("complete") or now - start > RETENTION or now - fetched_at < CACHE_FRESH_FOR:
            if "pirep_neg" not in data and now - start <= RETENTION:
                # cache from before negative reports were collected: add them
                data["pirep_neg"], data["pireps_neg_scanned"] = _fetch_negative_pireps(AwcClient(), start, end)
                cache.write_text(json.dumps(data))
                log.info("Added %d negative icing PIREP(s) to %s", len(data["pirep_neg"]), cache)
            return data
    if now - start > RETENTION:
        log.warning("%s is older than NOAA's 15-day retention and not cached; no icing reports available", day)
        return {"isigmet": [], "airsigmet": [], "gairmet": [], "pirep": [], "pirep_neg": [], "complete": False}

    client = AwcClient()
    isigmets, airsigmets = [], []
    t = start
    while t <= end:
        isigmets += client.get("isigmet", hazard="ice", date=_iso(t))
        airsigmets += client.get("airsigmet", hazard="ice", date=_iso(t))
        t += SIGMET_QUERY_STEP
    isigmets = _dedupe(isigmets, ("icaoId", "firId", "seriesId", "validTimeFrom", "base", "top"))
    airsigmets = [a for a in airsigmets if (a.get("hazard") or "").upper() == "ICE"]
    airsigmets = _dedupe(airsigmets, ("icaoId", "seriesId", "alphaChar", "validTimeFrom"))

    gairmets = []
    for hour in range(0, 24, GAIRMET_STEP_HOURS):
        t = start + dt.timedelta(hours=hour)
        if t <= end:
            gairmets += client.get("gairmet", hazard="ice", date=_iso(t))
    gairmets = _dedupe(gairmets, ("tag", "validTime", "issueTime", "base", "top"))

    pireps, t = [], start
    while t < end:
        window_end = min(t + PIREP_WINDOW, end)
        pireps += _fetch_pireps(client, t, window_end)
        t = window_end
    n_all = len(pireps)
    pireps = _dedupe([p for p in pireps if _has_icing(p)], ("obsTime", "lat", "lon", "fltLvl", "rawOb"))
    pirep_neg, n_neg_scanned = _fetch_negative_pireps(client, start, end)

    data = {
        "isigmet": isigmets,
        "airsigmet": airsigmets,
        "gairmet": gairmets,
        "pirep": pireps,
        "pireps_scanned": n_all,
        "pirep_neg": pirep_neg,
        "pireps_neg_scanned": n_neg_scanned,
        "complete": end >= start + dt.timedelta(days=1),
        "fetched_at": _iso(now),
    }
    cache.write_text(json.dumps(data))
    log.info(
        "Icing wx for %s: %d intl SIGMET(s), %d US SIGMET/AIRMET(s), %d G-AIRMET area(s), "
        "%d icing PIREP(s) out of %d, %d negative (US) -> %s",
        day, len(isigmets), len(airsigmets), len(gairmets), len(pireps), n_all, len(pirep_neg), cache,
    )
    return data


def _polygons(coords: list) -> list[np.ndarray]:
    """One or more (N, 2) lon/lat rings; multi-area SIGMETs ("AREAS")
    come as a list of coordinate lists."""
    if not coords:
        return []
    rings = coords if isinstance(coords[0], list) else [coords]
    out = []
    for ring in rings:
        pts = [(float(c["lon"]), float(c["lat"])) for c in ring if c.get("lon") is not None]
        if len(pts) >= 2 and pts[0] == pts[-1]:
            pts = pts[:-1]
        if len(pts) >= 3:
            out.append(np.array(pts))
    return out


def _hundreds_ft(value, fzl_base=None) -> Optional[float]:
    """G-AIRMET levels: '120' -> 12000 ft, 'SFC' -> 0, 'FZL' -> freezing level base."""
    if value is None:
        return None
    s = str(value).strip().upper()
    if s == "SFC":
        return 0.0
    if s == "FZL":
        return _hundreds_ft(fzl_base) if fzl_base not in (None, "") else 0.0
    try:
        return float(s) * 100
    except ValueError:
        return None


def advisories(data: dict) -> tuple[list[Advisory], int]:
    """Normalize SIGMET/AIRMET/G-AIRMET records into one Advisory per
    polygon; returns (advisories, n_records_without_a_usable_polygon)."""
    out, skipped = [], 0

    def add(coords, advisory_id: str, **fields) -> None:
        nonlocal skipped
        polys = _polygons(coords)
        if not polys:
            skipped += 1
        for k, poly in enumerate(polys):
            suffix = f" #{k + 1}" if len(polys) > 1 else ""
            out.append(Advisory(advisory_id=advisory_id + suffix, polygon=poly, **fields))

    for s in data.get("isigmet", []):
        add(
            s.get("coords"),
            f"{s.get('firId')} {s.get('seriesId')} {s.get('validTimeFrom')}",
            source="SIGMET",
            severity=(s.get("qualifier") or "SEV").upper(),
            base_ft=float(s.get("base") or 0),
            top_ft=float(s.get("top") or 60000),
            valid_from=float(s["validTimeFrom"]),
            valid_to=float(s["validTimeTo"]),
            text=s.get("rawSigmet") or f"{s.get('firName')} ICE {s.get('qualifier')}",
        )

    for s in data.get("airsigmet", []):
        lows = [v for v in (s.get("altitudeLow1"), s.get("altitudeLow2")) if v is not None]
        highs = [v for v in (s.get("altitudeHi1"), s.get("altitudeHi2")) if v is not None]
        kind = (s.get("airSigmetType") or "SIGMET").upper()
        add(
            s.get("coords"),
            f"{s.get('icaoId')} {s.get('seriesId')} {s.get('validTimeFrom')}",
            source=f"US_{kind}",
            severity="SEV" if kind == "SIGMET" else "MOD",
            base_ft=float(min(lows)) if lows else 0.0,
            top_ft=float(max(highs)) if highs else 60000.0,
            valid_from=float(s["validTimeFrom"]),
            valid_to=float(s["validTimeTo"]),
            text=s.get("rawAirSigmet") or "",
        )

    for g in data.get("gairmet", []):
        valid = dt.datetime.fromisoformat(g["validTime"].replace("Z", "+00:00")).timestamp()
        base = _hundreds_ft(g.get("base"), g.get("fzlbase"))
        top = _hundreds_ft(g.get("top"))
        add(
            g.get("coords"),
            f"{g.get('tag')} {g.get('validTime')}",
            source="G-AIRMET",
            severity=(g.get("severity") or "MOD").upper(),
            base_ft=base if base is not None else 0.0,
            top_ft=top if top is not None else 60000.0,
            valid_from=valid - GAIRMET_HALF_WINDOW_S,
            valid_to=valid + GAIRMET_HALF_WINDOW_S,
            text=f"G-AIRMET {g.get('tag')} ICE {g.get('severity')} {g.get('base')}-{g.get('top')}",
        )
    return out, skipped
