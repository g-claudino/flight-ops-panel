"""Raw OpenSky snapshots on disk.

While a day is being collected, main.py writes one file per poll:

    data/raw/YYYY-MM-DD/snapshot_HHMMSS.parquet

Once the day is complete, pack_day() merges them into one compressed file,
losslessly:

    data/raw/YYYY-MM-DD.parquet

The rows are sorted by aircraft and time, and OpenSky's 4-decimal positions
and 2-decimal altitudes, speeds and tracks are stored as scaled integers
(zstd compressed). The result is about 3.5x smaller. load_day() reads
either form and returns the same table.
"""
from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path
from typing import Iterator, Optional, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import RAW_DIR

log = logging.getLogger(__name__)

# column -> scale; stored as round(value * scale) when that is exact
SCALES = {
    "longitude": 10_000, "latitude": 10_000,
    "baro_altitude": 100, "geo_altitude": 100, "velocity": 100, "true_track": 100, "vertical_rate": 100,
    "time_position": 1,
}
STRING_COLUMNS = ["icao24", "callsign", "origin_country", "squawk"]
ZSTD_LEVEL = 9

Day = Union[str, dt.date]


def _day(day: Day) -> str:
    return day if isinstance(day, str) else day.isoformat()


def packed_path(day: Day) -> Path:
    return RAW_DIR / f"{_day(day)}.parquet"


def loose_files(day: Day) -> list[Path]:
    return sorted((RAW_DIR / _day(day)).glob("snapshot_*.parquet"))


def has_day(day: Day) -> bool:
    return packed_path(day).exists() or bool(loose_files(day))


def _epoch(day: str, hhmmss: str) -> float:
    stamp = dt.datetime.strptime(f"{day} {hhmmss}", "%Y-%m-%d %H%M%S")
    return stamp.replace(tzinfo=dt.timezone.utc).timestamp()


def _read_loose(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "snapshot_time" not in df.columns or not len(df):  # snapshots written before that column existed
        df["snapshot_time"] = _epoch(path.parent.name, path.stem.removeprefix("snapshot_"))
    return df


def _encode(df: pd.DataFrame) -> pd.DataFrame:
    """Scaled integers where exact; anything else is left as it is."""
    out = df.sort_values(["icao24", "snapshot_time"], kind="stable").reset_index(drop=True)
    out["snapshot_time"] = np.round(out["snapshot_time"].astype(float)).astype("int64")
    for col, scale in SCALES.items():
        if col not in out.columns:
            continue
        x = out[col].astype(float)
        scaled = x * scale
        if np.nanmax(np.abs(scaled - np.round(scaled)), initial=0.0) < 1e-6:
            out[col] = np.round(scaled).astype("Int64" if col == "time_position" else "Int32")
    return out


def _decode(df: pd.DataFrame) -> pd.DataFrame:
    for col, scale in SCALES.items():
        if col in df.columns and pd.api.types.is_integer_dtype(df[col]):
            df[col] = df[col].astype("float64") / scale
    df["snapshot_time"] = df["snapshot_time"].astype("float64")
    return df


def load_day(day: Day, start_hhmmss: Optional[str] = None, end_hhmmss: Optional[str] = None) -> pd.DataFrame:
    """All snapshots of one UTC day (optionally only between two HHMMSS
    times, inclusive), packed or not, ordered by snapshot time. Empty if
    nothing was recorded."""
    day = _day(day)
    lo = _epoch(day, start_hhmmss) if start_hhmmss else -np.inf
    hi = _epoch(day, end_hhmmss) if end_hhmmss else np.inf
    frames = []
    if packed_path(day).exists():
        packed = _decode(pd.read_parquet(packed_path(day)))
        frames.append(packed[(packed["snapshot_time"] >= lo) & (packed["snapshot_time"] <= hi)])
    for p in loose_files(day):
        stamp = p.stem.removeprefix("snapshot_")
        if (start_hhmmss is None or stamp >= start_hhmmss) and (end_hhmmss is None or stamp <= end_hhmmss):
            frames.append(_read_loose(p))
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return df.sort_values("snapshot_time", kind="stable").reset_index(drop=True)


def iter_snapshots(df: pd.DataFrame) -> Iterator[tuple[float, list[dict]]]:
    """(snapshot_time, states) per poll, as main.py saw them."""
    if df.empty:
        return
    for t, group in df.groupby("snapshot_time", sort=True):
        yield float(t), group.astype(object).where(group.notna(), None).to_dict("records")


def pack_day(day: Day) -> Optional[Path]:
    """Merge a day's per-poll files (and an earlier packed file, if any) into
    data/raw/DAY.parquet, check it reads back identically, then delete the
    per-poll files. Returns the packed path, or None if there was nothing
    to pack."""
    day = _day(day)
    loose = loose_files(day)
    if not loose:
        return None
    frames = [_read_loose(p) for p in loose]
    if packed_path(day).exists():
        frames.insert(0, _decode(pd.read_parquet(packed_path(day))))
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["icao24", "snapshot_time"], keep="last")
    encoded = _encode(df)

    out = packed_path(day)
    tmp = out.with_suffix(".parquet.tmp")
    table = pa.Table.from_pandas(encoded, preserve_index=False)
    pq.write_table(table, tmp, compression="zstd", compression_level=ZSTD_LEVEL,
                   use_dictionary=[c for c in STRING_COLUMNS if c in encoded.columns])
    _verify(df, tmp)
    tmp.replace(out)

    before = sum(p.stat().st_size for p in loose)
    for p in loose:
        p.unlink()
    try:
        (RAW_DIR / day).rmdir()
    except OSError:
        pass  # something else is in the folder; leave it
    log.info("Packed %s: %d snapshot file(s), %d rows, %.1f MB -> %.1f MB (%s)", day, len(loose), len(df),
             before / 1e6, out.stat().st_size / 1e6, out)
    return out


def _verify(original: pd.DataFrame, path: Path) -> None:
    """Raise if the packed file doesn't reproduce the original values."""
    back = _decode(pd.read_parquet(path))
    a = original.sort_values(["icao24", "snapshot_time"], kind="stable").reset_index(drop=True)
    if len(a) != len(back):
        raise RuntimeError(f"{path}: {len(back)} rows read back, expected {len(a)}")
    for col in a.columns:
        x, y = a[col], back[col]
        if col in SCALES or col == "snapshot_time":
            ok = np.allclose(x.astype(float), y.astype(float), rtol=0, atol=1e-6, equal_nan=True)
        else:
            ok = x.astype(object).where(x.notna(), None).tolist() == y.astype(object).where(y.notna(), None).tolist()
        if not ok:
            raise RuntimeError(f"{path}: column {col} differs after packing")
