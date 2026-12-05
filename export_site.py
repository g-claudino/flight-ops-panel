#!/usr/bin/env python3
"""Export the analysed data to docs/data/ for the static GitHub Pages panel
(docs/index.html), the browser-only twin of dashboard.py.

    python export_site.py                 # every analysed day
    python export_site.py --last-days 30  # keep the site small

Writes docs/data/index.json (days, aircraft types, airports), brazil.json
(Brazilian icing SIGMETs vs the GFS model, icing_brazil.py) and one
docs/data/day-YYYY-MM-DD.json per day with summaries: counts and crosswind
statistics per airport and aircraft type/manufacturer/registration
country/operator, routes, icing counts, and the notable events (strong
crosswind, icing encounters) listed individually. No per-aircraft list is
published. Commit and push docs/ to update the site.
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

from icing_analysis import brazil
from icing_analysis.history import load_history
from panel.data import CROSSWIND_REFERENCE, UNKNOWN, load_all
from panel.glossary import as_rows as glossary_rows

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


# ------------------------------------------------------------ Brazil vs GFS (icing_brazil.py)
def _brazil(last_days: int | None) -> dict | None:
    """Brazilian icing SIGMETs compared with the GFS grids: per day and FIR,
    area sums over the 3-hourly snapshots (divide by n for the average),
    one row per SIGMET, pilot reports, and saved case studies."""
    start = (dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=last_days)) if last_days else None
    firs = brazil.load_comparisons("firs", start)
    if firs.empty:
        return None
    daily = firs.groupby(["day", "fir"]).agg(
        n=("time_utc", "size"), n_sig=("sigmet_km2", lambda x: int((x > 0).sum())),
        **{c: (c, "sum") for c in brazil.AREA_COLUMNS},
    ).reset_index()
    sig = brazil.load_comparisons("sigmets", start)
    if len(sig):
        sig = sig.groupby(["day", "fir", "series", "valid"], sort=False).agg(
            severity=("severity", "first"), base_ft=("base_ft", "first"), top_ft=("top_ft", "first"),
            n=("time_utc", "size"), area_km2=("area_km2", "mean"), pct_potential=("pct_potential", "mean"),
            pct_slw=("pct_slw", "mean"), pct_slw_high=("pct_slw_high", "mean"),
            pct_area_slw_any_level=("pct_area_slw_any_level", "mean"), source=("source", "first"), text=("text", "first"),
        ).reset_index().round(1).sort_values(["day", "valid"], ascending=False)
    rep = brazil.load_comparisons("reports", start)
    sources = {}
    for p in sorted(brazil.BR_DIR.glob("messages_*.json")):
        if p.stem[-10:] in set(daily["day"]):
            sources[p.stem[-10:]] = json.loads(p.read_text()).get("sigmet_source")
    cases = [json.loads(p.read_text()) for p in sorted(brazil.BR_DIR.glob("case_*.json"))]
    return {
        "days": sorted(daily["day"].unique().tolist()),
        "sigmet_sources": sources,
        "daily": _table(daily, {c: c for c in daily.columns}),
        "sigmets": _table(sig, {c: c for c in sig.columns}) if len(sig) else {"cols": [], "rows": []},
        "reports": _table(rep, {c: c for c in ("time_utc", "lat", "lon", "fl", "icing", "model")})
                   if len(rep) else {"cols": [], "rows": []},
        "cases": cases,
    }


# ------------------------------------------------------------ summaries
# The public site gets per-day summaries, not one row per flight: counts and
# crosswind statistics grouped by the dimensions the site filters on, plus
# the notable events listed individually.
DIMS = ["manufacturer", "typecode", "origin_country", "operator"]
DIM_NAMES = {"manufacturer": "man", "typecode": "type", "origin_country": "country", "operator": "operator"}
NOTABLE_XW_KT = 15      # events listed individually from this crosswind ...
NOTABLE_PCT = 50        # ... or from this % of the type's maximum demonstrated
MAX_NOTABLE_PER_DAY = 1500
MAX_ICING_ROWS_PER_DAY = 1000
HIST_MAX_KT = 40


def _prepare(df: pd.DataFrame, aircraft: pd.DataFrame) -> pd.DataFrame:
    """Add the UTC day, epoch seconds and the aircraft attributes."""
    df = df.drop(columns=[c for c in [*DIMS, "registration"] if c in df.columns])
    ac = aircraft[["icao24", "registration", *DIMS]]
    df = df.merge(ac, on="icao24", how="left")
    for c in DIMS:
        df[c] = df[c].fillna(UNKNOWN).replace("", UNKNOWN)
    df["day"] = df["time"].dt.strftime("%Y-%m-%d")
    df["t"] = _epoch(df["time"])
    return df


def _cube(df: pd.DataFrame, keys: list[str], aggs: dict, names: dict) -> dict:
    if df.empty:
        return {"cols": [names.get(k, k) for k in keys] + list(aggs), "rows": []}
    out = df.groupby(keys, dropna=False).agg(**aggs).reset_index()
    return _table(out, {c: names.get(c, c) for c in out.columns})


def _event_summary(ev: pd.DataFrame) -> dict:
    """Per (event, airport, aircraft dims, runway confidence): counts,
    crosswind sum/max, a 1-kt histogram of the crosswind (so any threshold
    and the categories can be counted) and the comparison with the type's
    maximum demonstrated crosswind."""
    keys = ["event", "airport_ident", *DIMS, "conf"]
    ev = ev.assign(conf=ev["runway_confidence"].fillna("none"), airport_ident=ev["airport_ident"].fillna(UNKNOWN),
                   n50=(ev["pct_of_ref"] >= 50).astype(int))
    names = {**DIM_NAMES, "airport_ident": "airport"}
    cube = _cube(ev, keys, {
        "n": ("event", "size"), "nw": ("crosswind_kt", "count"), "sx": ("crosswind_kt", "sum"),
        "mx": ("crosswind_kt", "max"), "nr": ("pct_of_ref", "count"), "sp": ("pct_of_ref", "sum"),
        "mp": ("pct_of_ref", "max"), "n50": ("n50", "sum"),
    }, names)
    if not cube["rows"]:
        cube["cols"].append("h")
        return cube
    # histogram: flattened [bin, count, bin, count, ...] per row, bin = whole knots
    wind = ev.dropna(subset=["crosswind_kt"])
    wind = wind.assign(b=np.floor(wind["crosswind_kt"]).clip(upper=HIST_MAX_KT).astype(int))
    hist = wind.groupby([*keys, "b"], dropna=False).size()
    flat: dict[tuple, list[int]] = {}
    for (*key, b), n in hist.items():
        flat.setdefault(tuple(key), []).extend([int(b), int(n)])
    cols = cube["cols"]
    idx = [cols.index(names.get(k, k)) for k in keys]
    for row in cube["rows"]:
        for c in ("sx", "sp"):
            i = cols.index(c)
            row[i] = round(row[i], 1) if row[i] is not None else None
        row.append(flat.get(tuple(row[i] for i in idx), []))
    cols.append("h")
    return cube


def _notable_events(ev: pd.DataFrame) -> dict:
    cols = {
        "t": "t", "event": "event", "callsign": "callsign", "registration": "reg", "manufacturer": "man",
        "typecode": "type", "origin_country": "country", "operator": "operator", "airport_ident": "airport",
        "runway": "runway", "runway_confidence": "conf", "wdir": "wdir", "wspd": "wspd", "wgst": "wgst",
        "crosswind_kt": "xw", "crosswind_from": "xw_from", "gust_crosswind_kt": "gxw", "headwind_kt": "hw",
        "rawOb": "metar",
    }
    top = ev[(ev["crosswind_kt"] >= NOTABLE_XW_KT) | (ev["pct_of_ref"] >= NOTABLE_PCT)]
    if len(top) > MAX_NOTABLE_PER_DAY:
        half = MAX_NOTABLE_PER_DAY // 2
        top = pd.concat([top.nlargest(half, "crosswind_kt"), top.nlargest(half, "pct_of_ref")]).drop_duplicates(
            ["event", "icao24", "t"])
    return _table(top, cols)


def _icing_summary(ice: pd.DataFrame) -> dict:
    ice = ice.assign(sev=ice["max_severity_rank"].fillna(0).astype(int), enc=ice["encounter"].astype(bool),
                     np_=(ice["n_icing_pireps_nearby"].fillna(0) > 0).astype(int),
                     rep=ice["possible_pirep_reporter"].fillna(False).astype(bool).astype(int))
    return _cube(ice, [*DIMS, "enc", "sev"], {"n": ("enc", "size"), "np": ("np_", "sum"), "nrep": ("rep", "sum")},
                 DIM_NAMES)


def _icing_encounters(ice: pd.DataFrame) -> dict:
    enc = ice[ice["encounter"].astype(bool)]
    enc = enc.sort_values(["max_severity_rank", "n_icing_pireps_nearby"], ascending=False).head(MAX_ICING_ROWS_PER_DAY)
    return _table(enc, {
        "t": "t", "callsign": "callsign", "registration": "reg", "manufacturer": "man", "typecode": "type",
        "origin_country": "country", "operator": "operator", "max_severity_rank": "sev", "sources": "sources",
        "n_advisory_areas": "n_areas", "n_icing_pireps_nearby": "n_pireps", "possible_pirep_reporter": "reporter",
        "model_minutes_in_icing": "model_min", "min_alt_ft": "min_alt", "max_alt_ft": "max_alt",
    })


def _pair_summary(pairs: pd.DataFrame) -> dict:
    """Routes per aircraft dims, with each flight's duration (whole minutes)
    kept as a list for the histogram."""
    pairs = pairs.assign(dmin=pairs["duration_min"].round().astype(int))
    return _cube(pairs, ["from_airport", "to_airport", *DIMS], {"n": ("dmin", "size"), "d": ("dmin", lambda x: [int(v) for v in x])},
                 {**DIM_NAMES, "from_airport": "from", "to_airport": "to"})


def _flight_summary(fl: pd.DataFrame) -> dict:
    """Tracked flights (first to last sighting) only feed a headline number:
    grouped by the filter dimensions, without operator."""
    cube = _cube(fl, DIMS[:3], {"n": ("duration_min", "size"), "sd": ("duration_min", "sum")}, DIM_NAMES)
    i = cube["cols"].index("sd")
    for row in cube["rows"]:
        row[i] = round(row[i], 1)
    return cube


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--last-days", type=int, default=None, help="only export the most recent N days")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data = load_all()
    if data.time_range() is None:
        log.error("Nothing analysed yet; run build_day.py first")
        sys.exit(1)

    events = _prepare(data.events, data.aircraft)
    pairs = _prepare(data.pairs, data.aircraft)
    flights = _prepare(data.flights, data.aircraft)
    icing = _prepare(data.icing, data.aircraft)

    verif = data.verification.drop(columns="time") if len(data.verification) else pd.DataFrame(columns=["date"])
    days = sorted(set(events["day"]) | set(pairs["day"]) | set(flights["day"]) | set(icing["day"]) | set(verif["date"]))
    if args.last_days:
        days = days[-args.last_days:]

    if SITE_DATA.exists():
        shutil.rmtree(SITE_DATA)
    SITE_DATA.mkdir(parents=True)

    for day in days:
        payload = {
            "ev": _event_summary(events[events["day"] == day]),
            "top": _notable_events(events[events["day"] == day]),
            "ice": _icing_summary(icing[icing["day"] == day]),
            "icetop": _icing_encounters(icing[icing["day"] == day]),
            "pairs": _pair_summary(pairs[pairs["day"] == day]),
            "fl": _flight_summary(flights[flights["day"] == day]),
            "verif": _table(verif[verif["date"] == day], {
                c: c for c in ("product", "n_yes", "hit_yes", "n_mod", "hit_mod", "n_no", "correct_no",
                               "area_pct", "volume_pct")
            }),
        }
        (SITE_DATA / f"day-{day}.json").write_text(json.dumps(payload, separators=(",", ":")))

    exported = set(days)
    ev_out = events[events["day"].isin(exported)]
    airports = ev_out.drop_duplicates("airport_ident").set_index("airport_ident")[["airport_name", "airport_country"]]
    seen = pd.concat([df.loc[df["day"].isin(exported), ["manufacturer", "typecode", "origin_country"]]
                      for df in (events, pairs, flights, icing)])
    types = seen.groupby(["manufacturer", "typecode"]).size().reset_index()
    index = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "days": days,
        "types": types[["manufacturer", "typecode"]].values.tolist(),
        "reg_countries": sorted(seen["origin_country"].unique().tolist()),
        "airports": {k: [v["airport_name"], v["airport_country"]] for k, v in airports.iterrows()},
        "crosswind_ref": {
            r.typecode: [r.family, *(None if pd.isna(v) else float(v) for v in
                          (r.takeoff_kt, r.takeoff_gust_kt, r.landing_kt, r.landing_gust_kt)),
                         r.kind, r.confidence, r.source_type]
            for r in pd.read_csv(CROSSWIND_REFERENCE).itertuples()
        },
    }
    (SITE_DATA / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    (SITE_DATA / "glossary.json").write_text(json.dumps(glossary_rows(), ensure_ascii=False, separators=(",", ":")))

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
    br = _brazil(args.last_days)
    if br:
        (SITE_DATA / "brazil.json").write_text(json.dumps(br, ensure_ascii=False, separators=(",", ":")))
        log.info("Exported the Brazil comparison: %d day(s)", len(br["days"]))
    size_mb = sum(f.stat().st_size for f in SITE_DATA.iterdir()) / 1e6
    log.info("Exported %d day(s), %d events, %d aircraft types, %.1f MB -> %s",
             len(days), len(ev_out), len(types), size_mb, SITE_DATA)


if __name__ == "__main__":
    sys.exit(main())
