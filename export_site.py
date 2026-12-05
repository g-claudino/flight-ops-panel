#!/usr/bin/env python3
"""Export the analysed data to docs/data/ for the static GitHub Pages panel
(docs/index.html), the browser-only twin of dashboard.py.

    python export_site.py                 # every analysed day
    python export_site.py --last-days 30  # keep the site small

Writes docs/data/index.json (days, aircraft, airports) and one
docs/data/day-YYYY-MM-DD.json per day. Commit and push docs/ to update the
site.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from icing_analysis.history import load_history
from panel.data import CROSSWIND_REFERENCE, load_all

SITE_DATA = Path(__file__).resolve().parent / "docs" / "data"

log = logging.getLogger("export_site")


def _epoch(s: pd.Series) -> pd.Series:
    return (s - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)


def _table(df: pd.DataFrame, columns: dict[str, str]) -> dict:
    """Column-oriented JSON-able table; NaN -> null, numpy -> python."""
    out = df.reindex(columns=list(columns)).rename(columns=columns)
    out = out.astype(object).where(out.notna(), None)
    rows = [[v.item() if isinstance(v, np.generic) else v for v in row] for row in out.itertuples(index=False)]
    return {"cols": list(out.columns), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--last-days", type=int, default=None, help="only export the most recent N days")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data = load_all()
    if data.time_range() is None:
        log.error("Nothing analysed yet; run build_day.py first")
        sys.exit(1)

    events = data.events.assign(t=_epoch(data.events["time"]), day=data.events["time"].dt.strftime("%Y-%m-%d"))
    pairs = data.pairs.assign(t=_epoch(data.pairs["time"]), t_land=_epoch(data.pairs["landing_time"]),
                              day=data.pairs["time"].dt.strftime("%Y-%m-%d"))
    flights = data.flights.assign(t=_epoch(data.flights["time"]), day=data.flights["time"].dt.strftime("%Y-%m-%d"))
    icing = data.icing.assign(t=_epoch(data.icing["time"]), day=data.icing["time"].dt.strftime("%Y-%m-%d"))
    for df in (events, pairs, flights, icing):  # don't publish the tz-aware originals
        df.drop(columns=[c for c in ("time", "landing_time") if c in df], inplace=True)

    verif = data.verification.drop(columns="time") if len(data.verification) else pd.DataFrame(columns=["date"])
    days = sorted(set(events["day"]) | set(pairs["day"]) | set(flights["day"]) | set(icing["day"]) | set(verif["date"]))
    if args.last_days:
        days = days[-args.last_days:]

    if SITE_DATA.exists():
        shutil.rmtree(SITE_DATA)
    SITE_DATA.mkdir(parents=True)

    for day in days:
        payload = {
            "events": _table(events[events["day"] == day], {
                "event": "event", "icao24": "icao24", "callsign": "callsign", "t": "t", "airport_ident": "airport",
                "airport_country": "airport_country", "runway": "runway", "runway_confidence": "conf",
                "wdir": "wdir", "wspd": "wspd", "wgst": "wgst", "crosswind_kt": "xw", "crosswind_from": "xw_from",
                "headwind_kt": "hw", "gust_crosswind_kt": "gxw", "crosswind_category": "cat", "rawOb": "metar",
            }),
            "pairs": _table(pairs[pairs["day"] == day], {
                "icao24": "icao24", "callsign": "callsign", "t": "t", "t_land": "t_land", "from_airport": "from",
                "to_airport": "to", "from_country": "from_country", "to_country": "to_country",
                "duration_min": "dur",
            }),
            "flights": _table(flights[flights["day"] == day], {
                "icao24": "icao24", "callsign": "callsign", "t": "t", "duration_min": "dur",
            }),
            "icing": _table(icing[icing["day"] == day], {
                "icao24": "icao24", "callsign": "callsign", "t": "t", "encounter": "enc",
                "max_severity_rank": "sev", "sources": "sources", "n_advisory_areas": "n_areas",
                "n_icing_pireps_nearby": "n_pireps", "possible_pirep_reporter": "reporter",
                "model_minutes_in_icing": "model_min", "min_alt_ft": "min_alt", "max_alt_ft": "max_alt",
            }),
            "verif": _table(verif[verif["date"] == day], {
                c: c for c in ("product", "n_yes", "hit_yes", "n_mod", "hit_mod", "n_no", "correct_no",
                               "area_pct", "volume_pct")
            }),
        }
        (SITE_DATA / f"day-{day}.json").write_text(json.dumps(payload, separators=(",", ":")))

    exported = set(days)
    seen = set().union(*(set(df.loc[df["day"].isin(exported), "icao24"]) for df in (events, pairs, flights, icing)))
    aircraft = data.aircraft[data.aircraft["icao24"].isin(seen)]
    airports = (
        data.events[data.events["time"].dt.strftime("%Y-%m-%d").isin(exported)]
        .drop_duplicates("airport_ident").set_index("airport_ident")[["airport_name", "airport_country"]]
    )
    index = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "days": days,
        "aircraft": _table(aircraft, {
            "icao24": "icao24", "registration": "reg", "manufacturer": "manufacturer", "typecode": "type",
            "model": "model", "operator": "operator", "origin_country": "country",
        }),
        "airports": {k: [v["airport_name"], v["airport_country"]] for k, v in airports.iterrows()},
        "crosswind_ref": {
            r.typecode: [r.family, *(None if pd.isna(v) else float(v) for v in
                          (r.takeoff_kt, r.takeoff_gust_kt, r.landing_kt, r.landing_gust_kt)),
                         r.kind, r.confidence, r.source_type]
            for r in pd.read_csv(CROSSWIND_REFERENCE).itertuples()
        },
    }
    (SITE_DATA / "index.json").write_text(json.dumps(index, separators=(",", ":")))

    # Long-term G-AIRMET verification (icing_history.py), aggregated per month and lead.
    hv, hc = load_history()
    if len(hv):
        monthly = hv.groupby(["month", "lead_h"]).agg(
            hits=("hits", "sum"), misses=("misses", "sum"), false_alarms=("false_alarms", "sum"),
            correct_no=("correct_no", "sum"), volume_pct=("volume_pct", "mean"), forecasts=("hits", "size"),
        ).reset_index()
        monthly["volume_pct"] = monthly["volume_pct"].round(3)
        history = {
            "range": [hv["cycle"].min().strftime("%Y-%m-%d"), hv["cycle"].max().strftime("%Y-%m-%d")],
            "verif": _table(monthly, {c: c for c in monthly.columns}),
            "clim": _table(hc, {c: c for c in hc.columns}) if len(hc) else {"cols": [], "rows": []},
        }
        (SITE_DATA / "history.json").write_text(json.dumps(history, separators=(",", ":")))
        log.info("Exported icing history: %d month x lead rows", len(monthly))
    size_mb = sum(f.stat().st_size for f in SITE_DATA.iterdir()) / 1e6
    log.info("Exported %d day(s), %d aircraft, %.1f MB -> %s", len(days), len(aircraft), size_mb, SITE_DATA)


if __name__ == "__main__":
    sys.exit(main())
