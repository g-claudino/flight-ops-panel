"""Runway wind components from METAR wind groups.

METAR wind direction is degrees TRUE (unlike ATIS, which is magnetic), so
it is compared directly with OurAirports' true runway headings.
"""
from __future__ import annotations

import math
import re
from typing import Optional

VARIABLE_RANGE_RE = re.compile(r"\s(\d{3})V(\d{3})\s")


def _num(value) -> Optional[float]:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _directions_in_range(start: float, end: float) -> list[float]:
    span = (end - start) % 360
    return [(start + step) % 360 for step in range(int(span) + 1)]


def wind_components(wdir, wspd, wgst, runway_heading: float, raw_metar: str = "") -> dict:
    """Crosswind/headwind (knots) for a runway heading.

    crosswind_kt: steady crosswind magnitude; crosswind_from: "left"/"right".
    headwind_kt: negative means tailwind.
    gust_crosswind_kt: same geometry at gust speed.
    max_crosswind_kt: worst case across a variable-direction group
      (e.g. "180V250") or a VRB wind, at gust speed if reported.
    """
    speed = _num(wspd) or 0.0
    gust = _num(wgst)
    peak = max(speed, gust or 0.0)
    direction = _num(wdir)

    result = {
        "crosswind_kt": None,
        "crosswind_from": None,
        "headwind_kt": None,
        "gust_crosswind_kt": None,
        "max_crosswind_kt": None,
        "wind_variable": False,
    }

    if direction is None:  # "VRB": direction unknown, assume the worst
        result.update(wind_variable=True, max_crosswind_kt=peak)
        return result

    if speed == 0 and not gust:
        result.update(crosswind_kt=0.0, headwind_kt=0.0, gust_crosswind_kt=0.0, max_crosswind_kt=0.0)
        return result

    theta = math.radians(direction - runway_heading)
    cross = speed * math.sin(theta)
    result.update(
        crosswind_kt=round(abs(cross), 1),
        crosswind_from=("right" if cross > 0 else "left") if abs(cross) >= 0.5 else None,
        headwind_kt=round(speed * math.cos(theta), 1),
        gust_crosswind_kt=round(abs(gust * math.sin(theta)), 1) if gust else None,
    )

    directions = [direction]
    match = VARIABLE_RANGE_RE.search(f" {raw_metar} ")
    if match:
        result["wind_variable"] = True
        directions = _directions_in_range(float(match.group(1)), float(match.group(2)))
    result["max_crosswind_kt"] = round(
        max(abs(peak * math.sin(math.radians(d - runway_heading))) for d in directions), 1
    )
    return result


def crosswind_category(crosswind_kt: Optional[float]) -> Optional[str]:
    if crosswind_kt is None or math.isnan(crosswind_kt):
        return None
    if crosswind_kt < 5:
        return "negligible (<5 kt)"
    if crosswind_kt < 10:
        return "light (5-10 kt)"
    if crosswind_kt < 15:
        return "moderate (10-15 kt)"
    if crosswind_kt < 20:
        return "strong (15-20 kt)"
    return "very strong (>=20 kt)"
