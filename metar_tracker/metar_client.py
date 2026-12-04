"""Client for the NOAA Aviation Weather Center Data API.

Docs: https://aviationweather.gov/data/api/
Free, no API key needed. Rate limit: 100 requests/minute. Historical
lookback is limited to the previous 15 days, and a single request returns
at most ~400 entries.
"""
from __future__ import annotations

import datetime as dt
import logging
import math
from typing import Optional

import requests

METAR_URL = "https://aviationweather.gov/api/data/metar"

log = logging.getLogger(__name__)


class MetarClient:
    def __init__(self, timeout: float = 15.0):
        self.timeout = timeout
        self.session = requests.Session()

    def get_metars(
        self,
        station_ids: list[str],
        hours: float = 2.0,
        end_time: Optional[dt.datetime] = None,
    ) -> list[dict]:
        """Fetch METARs for the given ICAO station ids.

        hours: how far back to look from end_time (default: now). NOAA only
        retains ~15 days, so windows older than that come back empty.
        Returns a list of METAR records (parsed JSON), each including the
        raw METAR text under "rawOb".
        """
        if not station_ids:
            return []

        params = {
            "ids": ",".join(station_ids),
            "format": "json",
            "hours": math.ceil(hours),  # the API rejects fractional hours with a 400
        }
        if end_time is not None:
            params["date"] = end_time.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        resp = self.session.get(METAR_URL, params=params, timeout=self.timeout)
        resp.raise_for_status()
        records = resp.json() or []
        log.info("Fetched %d METAR record(s) for %d station(s)", len(records), len(station_ids))
        return records
