"""Global gridded icing potential from NOAA's GFS model (0.25 deg), read
straight from the public AWS archive (https://registry.opendata.aws/noaa-gfs-bdp-pds/,
from 2021, no key).

Only the needed GRIB messages are downloaded (HTTP byte ranges taken from
the .idx files): temperature, relative humidity and cloud water at 17
pressure levels, 1000 to 300 hPa. Valid times are every 3 h, each from the
most recent cycle (analysis or 3-h forecast), so the grids are a best
estimate of the atmosphere at that time, not a forecast for it.

Each grid cell and level gets a code:
    0  no icing potential
    1  icing potential: -20..0 degC and RH >= 85 % (the same first-guess
       rule as model.py)
    2  icing potential and the model has cloud liquid water there
       (>= 0.01 g/kg): supercooled liquid, the ingredient of icing
    3  as 2, with >= 0.1 g/kg of supercooled liquid: a rough proxy for
       the stronger icing that SIGMETs (severe) warn about

Pressure levels are converted to pressure altitude with the standard
atmosphere, which is what flight levels and ADS-B barometric altitude are,
so SIGMET levels (FL150/240) and aircraft altitudes compare directly.

One compressed file per day: data/gfs_icing/gfs_icing_YYYY-MM-DD.npz,
codes[time, level, lat, lon] (uint8), about 10-20 MB.
"""
from __future__ import annotations

import datetime as dt
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import requests

from aircraft_tracker.config import DATA_DIR

BUCKET_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
GFS_DIR = DATA_DIR / "gfs_icing"
LEVELS_HPA = [1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400, 350, 300]
VARIABLES = ["TMP", "RH", "CLMR"]
HOURS = list(range(0, 24, 3))
NLAT, NLON, RES = 721, 1440, 0.25  # 90N..90S, 0E..359.75E
ICING_T_MIN_K, ICING_T_MAX_K, ICING_RH_MIN = 253.15, 273.15, 85.0
SLW_MIN_KG_KG = 1e-5  # 0.01 g/kg cloud liquid water
SLW_HIGH_KG_KG = 1e-4  # 0.1 g/kg
WORKERS = 8
RETRIES = 3
NONE, POTENTIAL, SLW, SLW_HIGH = 0, 1, 2, 3
CODE_LABELS = {POTENTIAL: "T/RH potential", SLW: "supercooled liquid", SLW_HIGH: "supercooled liquid >= 0.1 g/kg"}

log = logging.getLogger(__name__)


def pressure_altitude_ft(p_hpa) -> np.ndarray:
    """ISA pressure altitude (what a flight level is)."""
    return (1 - (np.asarray(p_hpa, dtype=float) / 1013.25) ** 0.190284) * 145366.45


LEVELS_FT = pressure_altitude_ft(LEVELS_HPA)


def day_path(day: dt.date) -> Path:
    return GFS_DIR / f"gfs_icing_{day.isoformat()}.npz"


def _cycle(day: dt.date, hour: int) -> tuple[str, int, int]:
    """(YYYYMMDD, cycle hour, forecast hour) of the latest cycle for a valid time."""
    return day.strftime("%Y%m%d"), hour - hour % 6, hour % 6


def _file_url(ymd: str, cycle: int, fhour: int, session: requests.Session) -> str:
    name = f"gfs.t{cycle:02d}z.pgrb2.0p25.f{fhour:03d}"
    for sub in ("atmos/", ""):  # files before March 2021 have no atmos/ folder
        url = f"{BUCKET_URL}/gfs.{ymd}/{cycle:02d}/{sub}{name}"
        if session.head(url + ".idx", timeout=30).status_code == 200:
            return url
    raise FileNotFoundError(f"GFS {ymd} {cycle:02d}z f{fhour:03d} not in the AWS archive")


def _byte_ranges(idx_text: str) -> dict[tuple[str, int], tuple[int, Optional[int]]]:
    """(variable, level hPa) -> (first byte, last byte) from a GRIB .idx file."""
    lines = [l.split(":") for l in idx_text.strip().splitlines()]
    wanted = {}
    for i, parts in enumerate(lines):
        var, lev = parts[3], parts[4]
        if var in VARIABLES and lev.endswith(" mb"):
            try:
                p = int(float(lev[:-3]))
            except ValueError:
                continue
            if p in LEVELS_HPA:
                end = int(lines[i + 1][1]) - 1 if i + 1 < len(lines) else None
                wanted[(var, p)] = (int(parts[1]), end)
    return wanted


def _get(session: requests.Session, url: str, headers: Optional[dict] = None) -> bytes:
    for attempt in range(RETRIES + 1):
        try:
            resp = session.get(url, headers=headers, timeout=120)
            resp.raise_for_status()
            return resp.content
        except requests.RequestException:
            if attempt == RETRIES:
                raise
            time.sleep(5 * (attempt + 1))


def _decode(message: bytes) -> np.ndarray:
    import eccodes  # imported here so the rest of the panel works without it

    gid = eccodes.codes_new_from_message(message)
    try:
        ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
        values = eccodes.codes_get_values(gid).reshape(nj, ni)
    finally:
        eccodes.codes_release(gid)
    if (nj, ni) != (NLAT, NLON):
        raise ValueError(f"unexpected GFS grid {nj}x{ni}")
    return values


def fetch_fields(day: dt.date, hour: int, session: Optional[requests.Session] = None) -> dict[str, np.ndarray]:
    """TMP (K), RH (%), CLMR (kg/kg) as [level, lat, lon] arrays for one valid time."""
    session = session or requests.Session()
    ymd, cycle, fhour = _cycle(day, hour)
    url = _file_url(ymd, cycle, fhour, session)
    ranges = _byte_ranges(_get(session, url + ".idx").decode())
    missing = [(v, p) for v in VARIABLES for p in LEVELS_HPA if (v, p) not in ranges]
    if missing:
        raise ValueError(f"{url}: missing {missing[:5]}")

    def one(key):
        start, end = ranges[key]
        return key, _decode(_get(session, url, {"Range": f"bytes={start}-{'' if end is None else end}"}))

    with ThreadPoolExecutor(WORKERS) as pool:
        got = dict(pool.map(one, ranges))
    return {v: np.stack([got[(v, p)] for p in LEVELS_HPA]) for v in VARIABLES}


def icing_codes(fields: dict[str, np.ndarray]) -> np.ndarray:
    t, rh, clw = fields["TMP"], fields["RH"], fields["CLMR"]
    potential = (t >= ICING_T_MIN_K) & (t <= ICING_T_MAX_K) & (rh >= ICING_RH_MIN)
    codes = potential.astype(np.uint8)
    codes[potential & (clw >= SLW_MIN_KG_KG)] = SLW
    codes[potential & (clw >= SLW_HIGH_KG_KG)] = SLW_HIGH
    return codes


def build_day(day: dt.date, refresh: bool = False) -> Path:
    """Download and reduce one UTC day to icing codes (8 valid times)."""
    out = day_path(day)
    if out.exists() and not refresh:
        return out
    GFS_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    codes = np.zeros((len(HOURS), len(LEVELS_HPA), NLAT, NLON), dtype=np.uint8)
    for k, hour in enumerate(HOURS):
        t0 = time.time()
        codes[k] = icing_codes(fetch_fields(day, hour, session))
        log.info("GFS %s %02dZ: %.1f %% of grid points with icing potential (%.0f s)",
                 day, hour, 100 * (codes[k] > 0).mean(), time.time() - t0)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, codes=codes, hours=np.array(HOURS), levels_hpa=np.array(LEVELS_HPA))
    tmp.replace(out)
    load_day.cache_clear()
    log.info("GFS icing grids for %s -> %s (%.1f MB)", day, out, out.stat().st_size / 1e6)
    return out


@dataclass
class IcingGrid:
    day: dt.date
    codes: np.ndarray  # [time, level, lat, lon]
    hours: np.ndarray

    @property
    def times(self) -> np.ndarray:
        start = dt.datetime.combine(self.day, dt.time(), tzinfo=dt.timezone.utc).timestamp()
        return start + self.hours * 3600.0


@lru_cache(maxsize=3)
def load_day(day: dt.date) -> Optional[IcingGrid]:
    path = day_path(day)
    if not path.exists():
        return None
    with np.load(path) as z:
        return IcingGrid(day, z["codes"], z["hours"])


def grid_index(lat, lon) -> tuple[np.ndarray, np.ndarray]:
    """Nearest grid row/column for latitudes and longitudes (any range)."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    i = np.clip(np.round((90.0 - lat) / RES).astype(int), 0, NLAT - 1)
    j = np.round(np.mod(lon, 360.0) / RES).astype(int) % NLON
    return i, j


def grid_lat_lon() -> tuple[np.ndarray, np.ndarray]:
    return 90.0 - RES * np.arange(NLAT), RES * np.arange(NLON)


def level_index(alt_ft) -> np.ndarray:
    """Nearest pressure level for pressure altitudes (ft); -1 above 300 hPa
    (~FL300) or below 1000 hPa's level minus 1000 ft."""
    alt = np.asarray(alt_ft, dtype=float)
    k = np.abs(alt[..., None] - LEVELS_FT).argmin(axis=-1)
    k[(alt > LEVELS_FT[-1] + 1500) | ~np.isfinite(alt)] = -1
    return k


def at_points(times, lat, lon, alt_ft) -> np.ndarray:
    """Icing code at each 4-D point (nearest 3-hourly time, grid cell and
    level); -1 where the grid is missing or the altitude above ~FL300."""
    times = np.asarray(times, dtype=float)
    out = np.full(times.shape, -1, dtype=np.int8)
    if not len(times):
        return out
    i, j = grid_index(lat, lon)
    k = level_index(alt_ft)
    stamps = np.round(times / 10800.0) * 10800.0  # nearest 3-hourly valid time
    days = (stamps // 86400).astype(int)
    for d in np.unique(days):
        grid = load_day(dt.date(1970, 1, 1) + dt.timedelta(days=int(d)))
        sel = (days == d) & (k >= 0)
        if grid is None or not sel.any():
            continue
        tk = ((stamps[sel] - d * 86400) // 10800).astype(int)
        out[sel] = grid.codes[tk, k[sel], i[sel], j[sel]]
    return out
