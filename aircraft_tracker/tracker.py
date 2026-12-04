"""Stitches successive OpenSky state-vector snapshots into per-aircraft
flight records for a given day.

An aircraft (icao24) is considered to be on the same flight across polls
as long as it keeps being seen within `gap_seconds` of its last sighting.
Once it disappears for longer than that, the flight is closed and handed
back to the caller for persistence.

Takeoffs and landings are detected along the way:
- takeoff: an on-ground -> airborne transition between two polls, or an
  aircraft first seen low and climbing;
- landing: an airborne -> on-ground transition, or a flight whose last
  sighting (before it went stale) was low and descending, which is common
  because receivers lose aircraft on short final.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Optional

# Loose MSL ceiling for "first seen climbing" candidates; the crosswind
# analysis re-filters on height above the matched airport's elevation.
CLIMBING_CANDIDATE_MAX_ALT_M = 4000
CLIMBING_CANDIDATE_MIN_VRATE_MS = 2.5
DESCENDING_CANDIDATE_MAX_VRATE_MS = -1.5
# OpenSky's on_ground flag flickers while taxiing; a real airborne sample
# is at least ~60 kt even for light aircraft.
TAKEOFF_MIN_AIR_SPEED_MS = 30.0
# A takeoff right after a landing (or vice versa) is almost always the
# on_ground flag flickering, not a touch-and-go.
MIN_EVENT_SEPARATION_S = 120


def _iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).isoformat()


def _altitude(state: dict) -> Optional[float]:
    alt = state.get("baro_altitude")
    return alt if alt is not None else state.get("geo_altitude")


def _state_time(state: dict, snapshot_time: float) -> float:
    return state.get("time_position") or snapshot_time


@dataclass
class RunwayEvent:
    """A takeoff or landing. air_* is the airborne sample next to the
    event (first after takeoff, last before landing); ground_* the on-ground
    sample on the other side, when one was seen."""
    kind: str  # "takeoff" or "landing"
    icao24: str
    callsign: Optional[str]
    origin_country: Optional[str]
    detection: str  # ground_to_air / first_seen_climbing / air_to_ground / last_seen_descending
    air_time: float
    air_lat: float
    air_lon: float
    air_alt: Optional[float]
    air_track: Optional[float]
    air_vertical_rate: Optional[float]
    air_velocity: Optional[float]
    ground_time: Optional[float] = None
    ground_lat: Optional[float] = None
    ground_lon: Optional[float] = None
    ground_track: Optional[float] = None
    ground_velocity: Optional[float] = None

    def est_time(self) -> float:
        """Extrapolate liftoff/touchdown from the airborne sample's vertical
        rate, clamped by the on-ground sighting when we have one."""
        alt, vrate = self.air_alt, self.air_vertical_rate
        if self.kind == "takeoff":
            est = self.air_time
            if alt is not None and vrate and vrate > 0:
                est = self.air_time - alt / vrate
            if self.ground_time is not None:
                est = max(est, self.ground_time)
            return min(est, self.air_time)
        est = self.air_time
        if alt is not None and vrate and vrate < 0:
            est = self.air_time + alt / -vrate
        if self.ground_time is not None:
            est = min(est, self.ground_time)
        return max(est, self.air_time)

    def date(self) -> str:
        return dt.datetime.fromtimestamp(self.air_time, tz=dt.timezone.utc).date().isoformat()

    def as_row(self) -> dict:
        return {
            "event": self.kind,
            "icao24": self.icao24,
            "callsign": self.callsign,
            "origin_country": self.origin_country,
            "detection": self.detection,
            "est_time_utc": _iso(self.est_time()),
            "ground_time_utc": _iso(self.ground_time),
            "ground_lat": self.ground_lat,
            "ground_lon": self.ground_lon,
            "ground_track": self.ground_track,
            "ground_velocity_ms": self.ground_velocity,
            "air_time_utc": _iso(self.air_time),
            "air_lat": self.air_lat,
            "air_lon": self.air_lon,
            "air_altitude_m": self.air_alt,
            "air_track": self.air_track,
            "air_vertical_rate_ms": self.air_vertical_rate,
            "air_velocity_ms": self.air_velocity,
        }


@dataclass
class FlightRecord:
    icao24: str
    callsign: Optional[str]
    origin_country: Optional[str]
    first_seen: float
    last_seen: float
    first_lat: Optional[float]
    first_lon: Optional[float]
    last_lat: Optional[float] = None
    last_lon: Optional[float] = None
    min_alt: Optional[float] = None
    max_alt: Optional[float] = None
    n_updates: int = 1
    closed: bool = False
    last_state: Optional[dict] = None
    last_state_time: Optional[float] = None
    last_event_time: Optional[float] = None

    def update(self, state: dict, snapshot_time: float) -> None:
        self.last_seen = snapshot_time
        self.last_lat = state.get("latitude")
        self.last_lon = state.get("longitude")
        alt = _altitude(state)
        if alt is not None:
            self.min_alt = alt if self.min_alt is None else min(self.min_alt, alt)
            self.max_alt = alt if self.max_alt is None else max(self.max_alt, alt)
        if state.get("callsign"):
            self.callsign = state["callsign"].strip() or self.callsign
        self.n_updates += 1

    def date(self) -> str:
        return dt.datetime.fromtimestamp(self.first_seen, tz=dt.timezone.utc).date().isoformat()

    def as_row(self) -> dict:
        return {
            "icao24": self.icao24,
            "callsign": self.callsign,
            "origin_country": self.origin_country,
            "first_seen_utc": dt.datetime.fromtimestamp(self.first_seen, tz=dt.timezone.utc).isoformat(),
            "last_seen_utc": dt.datetime.fromtimestamp(self.last_seen, tz=dt.timezone.utc).isoformat(),
            "duration_s": round(self.last_seen - self.first_seen, 1),
            "first_lat": self.first_lat,
            "first_lon": self.first_lon,
            "last_lat": self.last_lat,
            "last_lon": self.last_lon,
            "min_altitude_m": self.min_alt,
            "max_altitude_m": self.max_alt,
            "n_updates": self.n_updates,
            "closed": self.closed,
        }


class FlightTracker:
    def __init__(self, gap_seconds: int = 900):
        self.gap_seconds = gap_seconds
        self.active: dict[str, FlightRecord] = {}

    def process_snapshot(self, states: list[dict], snapshot_time: float) -> list[RunwayEvent]:
        """Update tracked flights and return any takeoffs/landings detected."""
        events = []
        for state in states:
            icao24 = state.get("icao24")
            if not icao24 or state.get("latitude") is None:
                continue

            record = self.active.get(icao24)
            if record is None:
                alt = _altitude(state)
                record = FlightRecord(
                    icao24=icao24,
                    callsign=(state.get("callsign") or "").strip() or None,
                    origin_country=state.get("origin_country"),
                    first_seen=snapshot_time,
                    last_seen=snapshot_time,
                    first_lat=state.get("latitude"),
                    first_lon=state.get("longitude"),
                    min_alt=alt,
                    max_alt=alt,
                )
                self.active[icao24] = record
                if self._is_climbing_candidate(state):
                    events.append(self._event("takeoff", record, None, None, state, snapshot_time, "first_seen_climbing"))
            else:
                prev, prev_time = record.last_state, record.last_state_time
                now = _state_time(state, snapshot_time)
                recent = record.last_event_time is not None and now - record.last_event_time < MIN_EVENT_SEPARATION_S
                if prev is not None and not recent:
                    if (
                        prev.get("on_ground")
                        and not state.get("on_ground")
                        and (state.get("velocity") or 0) >= TAKEOFF_MIN_AIR_SPEED_MS
                    ):
                        events.append(self._event("takeoff", record, prev, prev_time, state, snapshot_time, "ground_to_air"))
                    elif (
                        not prev.get("on_ground")
                        and state.get("on_ground")
                        and (prev.get("velocity") or 0) >= TAKEOFF_MIN_AIR_SPEED_MS
                        and (prev.get("vertical_rate") or 0) <= 1.0
                    ):
                        events.append(self._event("landing", record, state, now, prev, prev_time, "air_to_ground"))
                record.update(state, snapshot_time)

            if events and events[-1].icao24 == icao24:
                record.last_event_time = events[-1].air_time
            record.last_state = state
            record.last_state_time = _state_time(state, snapshot_time)
        return events

    @staticmethod
    def _is_climbing_candidate(state: dict) -> bool:
        if state.get("on_ground"):
            return False
        alt = _altitude(state)
        vrate = state.get("vertical_rate")
        return (
            alt is not None
            and alt <= CLIMBING_CANDIDATE_MAX_ALT_M
            and (state.get("velocity") or 0) >= TAKEOFF_MIN_AIR_SPEED_MS
            and vrate is not None
            and vrate >= CLIMBING_CANDIDATE_MIN_VRATE_MS
        )

    @staticmethod
    def _is_descending_candidate(state: Optional[dict]) -> bool:
        if not state or state.get("on_ground"):
            return False
        alt = _altitude(state)
        vrate = state.get("vertical_rate")
        return (
            alt is not None
            and alt <= CLIMBING_CANDIDATE_MAX_ALT_M
            and (state.get("velocity") or 0) >= TAKEOFF_MIN_AIR_SPEED_MS
            and vrate is not None
            and vrate <= DESCENDING_CANDIDATE_MAX_VRATE_MS
        )

    @staticmethod
    def _event(
        kind: str,
        record: FlightRecord,
        ground_state: Optional[dict],
        ground_time: Optional[float],
        air_state: dict,
        air_snapshot_time: float,
        detection: str,
    ) -> RunwayEvent:
        ground_state = ground_state or {}
        callsign = (air_state.get("callsign") or "").strip() or record.callsign
        return RunwayEvent(
            kind=kind,
            icao24=record.icao24,
            callsign=callsign,
            origin_country=record.origin_country,
            detection=detection,
            air_time=_state_time(air_state, air_snapshot_time),
            air_lat=air_state.get("latitude"),
            air_lon=air_state.get("longitude"),
            air_alt=_altitude(air_state),
            air_track=air_state.get("true_track"),
            air_vertical_rate=air_state.get("vertical_rate"),
            air_velocity=air_state.get("velocity"),
            ground_time=ground_time,
            ground_lat=ground_state.get("latitude"),
            ground_lon=ground_state.get("longitude"),
            ground_track=ground_state.get("true_track"),
            ground_velocity=ground_state.get("velocity"),
        )

    def sweep_stale(self, now: float) -> tuple[list[FlightRecord], list[RunwayEvent]]:
        """Close flights not seen for longer than gap_seconds. Returns them,
        plus a landing event for each whose last sighting was low and
        descending."""
        finished, landings = [], []
        for icao24 in [k for k, v in self.active.items() if now - v.last_seen > self.gap_seconds]:
            record = self.active.pop(icao24)
            record.closed = True
            finished.append(record)
            if self._is_descending_candidate(record.last_state):
                landings.append(self._event(
                    "landing", record, None, None, record.last_state, record.last_state_time, "last_seen_descending",
                ))
        return finished, landings

    def flush_all(self) -> list[FlightRecord]:
        """Close every active flight (used on shutdown)."""
        finished = list(self.active.values())
        self.active.clear()
        for record in finished:
            record.closed = False  # still in-progress when flushed, not a natural end
        return finished
