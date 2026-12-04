"""Thin client for the OpenSky Network REST API.

Docs: https://openskynetwork.github.io/opensky-api/rest.html

Works anonymously (400 credits/day, coarser rate limit) or with a free
OAuth2 client (4000 credits/day) registered at opensky-network.org.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import requests
from requests.adapters import HTTPAdapter, Retry

TOKEN_URL = (
    "https://auth.opensky-network.org/auth/realms/opensky-network/"
    "protocol/openid-connect/token"
)
STATES_URL = "https://opensky-network.org/api/states/all"

# Order of fields in each row of the `states` array returned by the API.
STATE_VECTOR_FIELDS = [
    "icao24",
    "callsign",
    "origin_country",
    "time_position",
    "last_contact",
    "longitude",
    "latitude",
    "baro_altitude",
    "on_ground",
    "velocity",
    "true_track",
    "vertical_rate",
    "sensors",
    "geo_altitude",
    "squawk",
    "spi",
    "position_source",
    "category",
]

ANONYMOUS_DAILY_CREDITS = 400
AUTHENTICATED_DAILY_CREDITS = 4000

log = logging.getLogger(__name__)


class RateLimited(Exception):
    """Daily credits used up (HTTP 429); retry_after is in seconds."""

    def __init__(self, retry_after: Optional[float]):
        super().__init__(f"OpenSky credits exhausted, retry after {retry_after} s")
        self.retry_after = retry_after


def request_credit_cost(bbox: Optional[tuple[float, float, float, float]]) -> int:
    """Credits one /states/all call costs, by the area of the box in sq. degrees."""
    if bbox is None:
        return 4
    lamin, lomin, lamax, lomax = bbox
    area = abs(lamax - lamin) * abs(lomax - lomin)
    if area <= 25:
        return 1
    if area <= 100:
        return 2
    if area <= 400:
        return 3
    return 4


class OpenSkyClient:
    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        timeout: float = 15.0,
    ):
        self.client_id = client_id
        self.client_secret = client_secret
        self.timeout = timeout
        self._token: Optional[str] = None
        self._token_expiry: float = 0.0

        self.session = requests.Session()
        retry = Retry(
            total=3,
            backoff_factor=1.5,
            # 429 is not retried: it means the daily credits are gone and the
            # caller has to wait (see RateLimited).
            status_forcelist=(500, 502, 503, 504),
            allowed_methods=("GET", "POST"),
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    def _authenticated(self) -> bool:
        return bool(self.client_id and self.client_secret)

    def _get_token(self) -> Optional[str]:
        if not self._authenticated():
            return None
        if self._token and time.time() < self._token_expiry - 30:
            return self._token

        resp = self.session.post(
            TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        self._token = payload["access_token"]
        self._token_expiry = time.time() + payload.get("expires_in", 1800)
        return self._token

    def get_states(
        self, bbox: Optional[tuple[float, float, float, float]] = None
    ) -> tuple[float, list[dict]]:
        """Fetch the current global (or bbox-limited) state vectors.

        bbox, if given, is (lamin, lomin, lamax, lomax).
        Returns (server_timestamp, list of state-vector dicts).
        """
        params = {}
        if bbox is not None:
            lamin, lomin, lamax, lomax = bbox
            params = {"lamin": lamin, "lomin": lomin, "lamax": lamax, "lomax": lomax}

        headers = {}
        token = self._get_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"

        resp = self.session.get(
            STATES_URL, params=params, headers=headers, timeout=self.timeout
        )
        if resp.status_code == 429:
            retry_after = resp.headers.get("X-Rate-Limit-Retry-After-Seconds")
            raise RateLimited(float(retry_after) if retry_after else None)
        resp.raise_for_status()
        remaining = resp.headers.get("X-Rate-Limit-Remaining")
        if remaining is not None:
            log.debug("OpenSky credits remaining today: %s", remaining)
        payload = resp.json()

        timestamp = payload.get("time", time.time())
        raw_states = payload.get("states") or []
        states = [
            dict(zip(STATE_VECTOR_FIELDS, row + [None] * (len(STATE_VECTOR_FIELDS) - len(row))))
            for row in raw_states
        ]
        return timestamp, states
