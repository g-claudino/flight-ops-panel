"""Build airborne trajectories for one UTC day from the raw OpenSky snapshots."""
from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pandas as pd

from aircraft_tracker.config import RAW_DIR

from .geometry import wrap_lon_delta

M_TO_FT = 3.28084
COLUMNS = ["icao24", "callsign", "time_position", "latitude", "longitude",
           "baro_altitude", "geo_altitude", "on_ground", "velocity", "vertical_rate", "snapshot_time"]

log = logging.getLogger(__name__)


def _read_snapshot(path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "snapshot_time" not in df.columns:  # snapshots written before that column existed
        stamp = dt.datetime.strptime(f"{path.parent.name} {path.stem.removeprefix('snapshot_')}", "%Y-%m-%d %H%M%S")
        df["snapshot_time"] = stamp.replace(tzinfo=dt.timezone.utc).timestamp()
    return df.reindex(columns=COLUMNS)


def load_trajectories(day: dt.date, gap_minutes: int = 15, step_s: int = 120) -> pd.DataFrame:
    """One row per airborne position: flight_id, icao24, callsign, time
    (epoch s), lat, lon, alt_ft, interpolated. A flight is split when the
    aircraft is unseen for more than gap_minutes. If step_s > 0, positions
    are linearly interpolated every step_s seconds between consecutive
    reports less than gap_minutes apart."""
    files = sorted((RAW_DIR / day.isoformat()).glob("snapshot_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No raw snapshots in {RAW_DIR / day.isoformat()} (run main.py with --raw-every 1)")
    df = pd.concat([_read_snapshot(f) for f in files], ignore_index=True)

    df["time"] = df["time_position"].fillna(df["snapshot_time"]).astype(float)
    df["alt_m"] = df["baro_altitude"].fillna(df["geo_altitude"])
    df = df[(df["on_ground"] != True) & df["latitude"].notna() & df["alt_m"].notna()]  # noqa: E712
    df = df.drop_duplicates(["icao24", "time"]).sort_values(["icao24", "time"])

    gap = df.groupby("icao24")["time"].diff()
    df["flight_seq"] = (gap.isna() | (gap > gap_minutes * 60)).groupby(df["icao24"]).cumsum()
    df["flight_id"] = df["icao24"] + "-" + df["flight_seq"].astype(str)
    callsign = (
        df.assign(callsign=df["callsign"].str.strip().replace("", np.nan))
        .groupby("flight_id")["callsign"].agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
    )

    traj = pd.DataFrame({
        "flight_id": df["flight_id"].to_numpy(),
        "icao24": df["icao24"].to_numpy(),
        "time": df["time"].to_numpy(),
        "lat": df["latitude"].to_numpy(dtype=float),
        "lon": df["longitude"].to_numpy(dtype=float),
        "alt_ft": df["alt_m"].to_numpy(dtype=float) * M_TO_FT,
        "interpolated": False,
    })
    if step_s > 0:
        traj = pd.concat([traj, _interpolate(traj, step_s, gap_minutes * 60)], ignore_index=True)
    traj["callsign"] = traj["flight_id"].map(callsign)
    traj = traj.sort_values("time", kind="stable").reset_index(drop=True)
    log.info(
        "Loaded %d snapshot(s): %d flight(s), %d reported + %d interpolated position(s)",
        len(files), traj["flight_id"].nunique(), (~traj["interpolated"]).sum(), traj["interpolated"].sum(),
    )
    return traj


def _interpolate(traj: pd.DataFrame, step_s: int, max_gap_s: float) -> pd.DataFrame:
    nxt = traj.groupby("flight_id")[["time", "lat", "lon", "alt_ft"]].shift(-1)
    gap = (nxt["time"] - traj["time"]).to_numpy()
    n_new = np.where((gap > step_s) & (gap <= max_gap_s), np.ceil(gap / step_s) - 1, 0).astype(int)
    if n_new.sum() == 0:
        return traj.iloc[0:0]

    rows = np.repeat(np.arange(len(traj)), n_new)
    k = np.arange(len(rows)) - np.repeat(np.cumsum(n_new) - n_new, n_new) + 1  # 1..n within each gap
    frac = k * step_s / gap[rows]
    base, end = traj.iloc[rows], nxt.iloc[rows]
    lon = base["lon"].to_numpy() + frac * wrap_lon_delta(end["lon"].to_numpy() - base["lon"].to_numpy())
    return pd.DataFrame({
        "flight_id": base["flight_id"].to_numpy(),
        "icao24": base["icao24"].to_numpy(),
        "time": base["time"].to_numpy() + k * step_s,
        "lat": base["lat"].to_numpy() + frac * (end["lat"].to_numpy() - base["lat"].to_numpy()),
        "lon": (lon + 180.0) % 360.0 - 180.0,
        "alt_ft": base["alt_ft"].to_numpy() + frac * (end["alt_ft"].to_numpy() - base["alt_ft"].to_numpy()),
        "interpolated": True,
    })
