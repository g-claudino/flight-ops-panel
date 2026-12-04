"""Small vectorized geometry helpers (no shapely dependency)."""
from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def wrap_lon_delta(dlon):
    """Shortest signed longitude difference, in (-180, 180]."""
    return (dlon + 180.0) % 360.0 - 180.0


def points_in_polygon(lon: np.ndarray, lat: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Even-odd ray casting. polygon is an (N, 2) array of (lon, lat).
    Polygons spanning the antimeridian are handled by shifting to 0..360."""
    px, py = polygon[:, 0].astype(float), polygon[:, 1].astype(float)
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    if px.max() - px.min() > 180:
        px = np.where(px < 0, px + 360, px)
        lon = np.where(lon < 0, lon + 360, lon)

    inside = np.zeros(lon.shape, dtype=bool)
    xj, yj = px[-1], py[-1]
    for xi, yi in zip(px, py):
        crosses = (yi > lat) != (yj > lat)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_at_lat = (xj - xi) * (lat - yi) / (yj - yi) + xi
        inside ^= crosses & (lon < x_at_lat)
        xj, yj = xi, yi
    return inside


def polygon_bbox(polygon: np.ndarray) -> tuple[float, float, float, float]:
    """(lon_min, lat_min, lon_max, lat_max); a polygon crossing the
    antimeridian gets the full longitude range so prefilters stay safe."""
    lon, lat = polygon[:, 0], polygon[:, 1]
    if lon.max() - lon.min() > 180:
        return -180.0, float(lat.min()), 180.0, float(lat.max())
    return float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())
