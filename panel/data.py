"""Loads every analysed day into a few tidy tables for the panel.

- events:  airport-matched takeoffs and landings, with crosswind
           (data/crosswind/crosswind_{takeoffs,landings}_*.csv)
- pairs:   takeoff -> next landing of the same aircraft = one flight with a
           real airborne duration and a route
- flights: tracked flights (data/flights/*.csv), first to last sighting
- icing:   flights with icing evidence (data/icing/icing_flights_*.csv)
- aircraft: one row per ICAO24 seen, with registration country and the
           OpenSky aircraft database (manufacturer, type, registration)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from aircraft_tracker.aircraft_db import load_aircraft_db
from aircraft_tracker.config import DATA_DIR, FLIGHTS_DIR, LANDINGS_DIR, TAKEOFFS_DIR

CROSSWIND_DIR = DATA_DIR / "crosswind"
CROSSWIND_REFERENCE = Path(__file__).resolve().parent.parent / "crosswind_analysis" / "max_demonstrated_crosswind.csv"
ICING_DIR = DATA_DIR / "icing"
PAIR_MAX_HOURS = 20
UNKNOWN = "(unknown)"
CONFIDENCE_ORDER = ["low", "medium", "high"]

EVENT_COLUMNS = [
    "event", "icao24", "callsign", "origin_country", "detection", "est_time_utc",
    "airport_ident", "airport_name", "airport_country", "runway", "runway_confidence",
    "metar_station", "wdir", "wspd", "wgst", "rawOb",
    "crosswind_kt", "crosswind_from", "headwind_kt", "gust_crosswind_kt", "max_crosswind_kt", "crosswind_category",
]
DAY_RE = re.compile(r"(\d{4}-\d{2}-\d{2})\.csv$")


def data_signature() -> tuple:
    """Changes whenever an input file changes; used as the cache key."""
    files = [
        *CROSSWIND_DIR.glob("crosswind_*s_*.csv"), *FLIGHTS_DIR.glob("flights_*.csv"),
        *ICING_DIR.glob("icing_flights_*.csv"), *ICING_DIR.glob("icing_verification_2*.csv"),
    ]
    return tuple(sorted((str(f), f.stat().st_mtime) for f in files))


def _read_all(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(paths) if p.stat().st_size > 1]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, format="ISO8601")


def load_events() -> pd.DataFrame:
    df = _read_all(list(CROSSWIND_DIR.glob("crosswind_*s_*.csv")))
    if df.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS + ["time"])
    df = df.reindex(columns=EVENT_COLUMNS)
    df["time"] = _utc(df["est_time_utc"])
    df["airport_country"] = df["airport_country"].fillna(UNKNOWN)
    wdir = df["wdir"].astype("string")  # degrees or "VRB"
    df["wdir"] = wdir.str.replace(r"\.0$", "", regex=True)
    return df.drop_duplicates(["event", "icao24", "est_time_utc"]).sort_values("time").reset_index(drop=True)


def build_pairs(events: pd.DataFrame) -> pd.DataFrame:
    """A takeoff followed by the same aircraft's next event being a landing
    within PAIR_MAX_HOURS is one observed flight."""
    e = events.sort_values(["icao24", "time"])
    nxt = e.groupby("icao24")[["event", "time", "airport_ident", "airport_country", "callsign"]].shift(-1)
    hours = (nxt["time"] - e["time"]).dt.total_seconds() / 3600
    ok = (e["event"] == "takeoff") & (nxt["event"] == "landing") & (hours > 0) & (hours <= PAIR_MAX_HOURS)
    return pd.DataFrame({
        "icao24": e.loc[ok, "icao24"],
        "callsign": e.loc[ok, "callsign"].fillna(nxt.loc[ok, "callsign"]),
        "time": e.loc[ok, "time"],
        "landing_time": nxt.loc[ok, "time"],
        "from_airport": e.loc[ok, "airport_ident"],
        "to_airport": nxt.loc[ok, "airport_ident"],
        "from_country": e.loc[ok, "airport_country"],
        "to_country": nxt.loc[ok, "airport_country"],
        "duration_min": (hours[ok] * 60).round(1),
    }).reset_index(drop=True)


def load_flights() -> pd.DataFrame:
    df = _read_all(list(FLIGHTS_DIR.glob("flights_*.csv")))
    if df.empty:
        return pd.DataFrame(columns=["icao24", "callsign", "origin_country", "time", "duration_min"])
    df = df.drop_duplicates(["icao24", "first_seen_utc"], keep="last")
    df["time"] = _utc(df["first_seen_utc"])
    df["duration_min"] = (df["duration_s"] / 60).round(1)
    return df


def load_icing() -> pd.DataFrame:
    df = _read_all(list(ICING_DIR.glob("icing_flights_*.csv")))
    if df.empty:
        return pd.DataFrame(columns=["icao24", "callsign", "time", "encounter"])
    df["time"] = _utc(df["first_exposure_utc"])
    # "Encounter" = flew through a reported/forecast icing area or near an icing
    # pilot report; model-only hits are just potential icing conditions.
    df["encounter"] = (df["n_advisory_areas"] > 0) | (df["n_icing_pireps_nearby"] > 0)
    return df


def load_icing_verification() -> pd.DataFrame:
    """Per-day, per-product counts of icing PIREPs inside/outside the
    advisories (icing_analysis/verification.py)."""
    df = _read_all(list(ICING_DIR.glob("icing_verification_2*.csv")))
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")
    return df


def build_aircraft(*tables: pd.DataFrame) -> pd.DataFrame:
    seen = pd.concat(
        [t[["icao24", "origin_country"]] for t in tables if "origin_country" in t and len(t)]
        + [t[["icao24"]] for t in tables if "origin_country" not in t and len(t)],
        ignore_index=True,
    )
    if seen.empty:
        return pd.DataFrame(columns=["icao24", "origin_country", "registration", "manufacturer", "typecode", "model", "operator"])
    countries = seen.dropna(subset=["origin_country"]).groupby("icao24")["origin_country"].agg(lambda s: s.mode().iat[0])
    aircraft = pd.DataFrame({"icao24": seen["icao24"].unique()})
    aircraft["origin_country"] = aircraft["icao24"].map(countries).fillna(UNKNOWN)
    db = load_aircraft_db()
    aircraft = aircraft.merge(db, on="icao24", how="left")
    for col in ("manufacturer", "typecode"):
        aircraft[col] = aircraft[col].fillna(UNKNOWN)
    aircraft["label"] = (
        aircraft["registration"].fillna("?") + " · " + aircraft["typecode"].replace(UNKNOWN, "?") + " · " + aircraft["icao24"]
    )
    return aircraft


@dataclass
class PanelData:
    events: pd.DataFrame
    pairs: pd.DataFrame
    flights: pd.DataFrame
    icing: pd.DataFrame
    aircraft: pd.DataFrame
    pending_days: list[str] = field(default_factory=list)
    verification: pd.DataFrame = field(default_factory=pd.DataFrame)

    def time_range(self) -> Optional[tuple[pd.Timestamp, pd.Timestamp]]:
        times = pd.concat([t["time"] for t in (self.events, self.flights, self.icing) if len(t)])
        return (times.min(), times.max()) if len(times) else None


def add_crosswind_reference(events: pd.DataFrame, aircraft: pd.DataFrame) -> pd.DataFrame:
    """Compare each event's crosswind with the aircraft type's maximum
    demonstrated crosswind (or manufacturer guideline) from
    crosswind_analysis/max_demonstrated_crosswind.csv.

    A reference can have a steady value, a gust value ("33 kt gusting 38 kt"),
    or only a gust-inclusive value (which then also bounds the steady wind).

    ref_kt / ref_gust_kt: the takeoff or landing reference values for the type;
    pct_of_ref: the larger of steady crosswind / ref_kt and gust crosswind /
      ref_gust_kt, in %; ref_basis says which one; xw_vs_ref_kt is the
      crosswind used for it."""
    ref = pd.read_csv(CROSSWIND_REFERENCE).rename(columns={
        "family": "ref_family", "kind": "ref_kind",
        "confidence": "ref_confidence", "source_type": "ref_source_type", "source": "ref_source",
    })
    e = events.merge(aircraft[["icao24", "typecode"]], on="icao24", how="left").merge(ref, on="typecode", how="left")
    takeoff = e["event"] == "takeoff"
    gust_ref = np.where(takeoff, e["takeoff_gust_kt"], e["landing_gust_kt"]).astype(float)
    steady_ref = np.where(takeoff, e["takeoff_kt"], e["landing_kt"]).astype(float)
    steady_ref = np.where(np.isnan(steady_ref), gust_ref, steady_ref)
    gust_xw = np.fmax(e["gust_crosswind_kt"], e["crosswind_kt"])
    r_steady = e["crosswind_kt"] / steady_ref
    r_gust = np.where(~np.isnan(gust_ref) & e["gust_crosswind_kt"].notna(), gust_xw / gust_ref, np.nan)
    gust_wins = np.nan_to_num(r_gust, nan=-1) > np.nan_to_num(r_steady, nan=-1)
    e["ref_kt"], e["ref_gust_kt"] = steady_ref, gust_ref
    e["ref_basis"] = np.where(np.isnan(steady_ref), None, np.where(gust_wins, "gust", "steady"))
    e["xw_vs_ref_kt"] = np.where(gust_wins, gust_xw, e["crosswind_kt"])
    e["pct_of_ref"] = (100 * np.fmax(r_steady, r_gust)).round(1)
    return e.drop(columns=["takeoff_kt", "landing_kt", "takeoff_gust_kt", "landing_gust_kt"])


def pending_days() -> list[str]:
    """Days with takeoffs/landings logged but no crosswind analysis yet."""
    logged = {m.group(1) for d in (TAKEOFFS_DIR, LANDINGS_DIR) for p in d.glob("*.csv") if (m := DAY_RE.search(p.name))}
    analysed = {m.group(1) for p in CROSSWIND_DIR.glob("crosswind_*s_*.csv") if (m := DAY_RE.search(p.name))}
    return sorted(logged - analysed)


def load_all() -> PanelData:
    events = load_events()
    flights = load_flights()
    icing = load_icing()
    aircraft = build_aircraft(events, flights, icing)
    events = add_crosswind_reference(events, aircraft)
    return PanelData(events, build_pairs(events), flights, icing, aircraft, pending_days(), load_icing_verification())


@dataclass
class Filters:
    start: pd.Timestamp
    end: pd.Timestamp  # exclusive
    manufacturers: list[str] = field(default_factory=list)
    typecodes: list[str] = field(default_factory=list)
    reg_countries: list[str] = field(default_factory=list)
    takeoff_countries: list[str] = field(default_factory=list)  # takeoff airport country
    landing_countries: list[str] = field(default_factory=list)  # landing airport country
    aircraft: list[str] = field(default_factory=list)  # icao24
    callsign: str = ""

    def aircraft_set(self, aircraft: pd.DataFrame) -> Optional[set]:
        """ICAO24s allowed by the aircraft filters, or None if unrestricted."""
        a = aircraft
        if self.manufacturers:
            a = a[a["manufacturer"].isin(self.manufacturers)]
        if self.typecodes:
            a = a[a["typecode"].isin(self.typecodes)]
        if self.reg_countries:
            a = a[a["origin_country"].isin(self.reg_countries)]
        if self.aircraft:
            a = a[a["icao24"].isin(self.aircraft)]
        restricted = self.manufacturers or self.typecodes or self.reg_countries or self.aircraft
        return set(a["icao24"]) if restricted else None

    def apply(self, df: pd.DataFrame, allowed: Optional[set]) -> pd.DataFrame:
        """Period, aircraft and callsign filters."""
        if df.empty:
            return df
        out = df[(df["time"] >= self.start) & (df["time"] < self.end)]
        if allowed is not None:
            out = out[out["icao24"].isin(allowed)]
        if self.callsign:
            out = out[out["callsign"].fillna("").str.contains(self.callsign.strip(), case=False, regex=False)]
        return out

    def apply_airport_countries(self, events, pairs, flights, icing):
        """Takeoff/landing airport-country filters.

        Takeoffs keep those from the chosen takeoff countries and landings
        those in the chosen landing countries. When only one side is set, the
        other event type is limited to the same aircraft (e.g. takeoff country
        = Japan shows the landings of aircraft that took off in Japan).
        Takeoff->landing flights must match both sides; icing and tracked
        flights are limited to the aircraft that remain."""
        to_c, ld_c = self.takeoff_countries, self.landing_countries
        if not (to_c or ld_c) or events.empty:
            return events, pairs, flights, icing
        to = events[events["event"] == "takeoff"]
        ld = events[events["event"] == "landing"]
        if to_c:
            to = to[to["airport_country"].isin(to_c)]
        if ld_c:
            ld = ld[ld["airport_country"].isin(ld_c)]
        if to_c and not ld_c:
            ld = ld[ld["icao24"].isin(to["icao24"])]
        if ld_c and not to_c:
            to = to[to["icao24"].isin(ld["icao24"])]
        events = pd.concat([to, ld]).sort_values("time")
        if to_c and len(pairs):
            pairs = pairs[pairs["from_country"].isin(to_c)]
        if ld_c and len(pairs):
            pairs = pairs[pairs["to_country"].isin(ld_c)]
        ids = set(events["icao24"]) | set(pairs["icao24"]) if len(pairs) else set(events["icao24"])
        return events, pairs, flights[flights["icao24"].isin(ids)], icing[icing["icao24"].isin(ids)]
