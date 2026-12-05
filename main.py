#!/usr/bin/env python3
"""Poll OpenSky Network and log every flight seen, day by day.

Examples:
    # Run continuously. The default interval is the shortest that fits the
    # daily credit budget (anonymous + global: every 15 min; with a free
    # account: every 5 min).
    python main.py

    # Run with an authenticated client (register free at opensky-network.org,
    # set OPENSKY_CLIENT_ID/SECRET in .env first) and poll every 90s
    python main.py --interval 90

    # Restrict to a region, e.g. roughly Brazil (lamin,lomin,lamax,lomax)
    python main.py --bbox="-34,-74,5,-34"

    # Single poll, useful for testing or running from cron
    python main.py --once
"""
from __future__ import annotations

import argparse
import logging
import math
import signal
import sys
import time

import requests

from aircraft_tracker.config import SETTINGS
from aircraft_tracker.opensky_client import (
    ANONYMOUS_DAILY_CREDITS,
    AUTHENTICATED_DAILY_CREDITS,
    OpenSkyClient,
    RateLimited,
    request_credit_cost,
)
from aircraft_tracker.storage import append_events, append_flights, append_raw_snapshot
from aircraft_tracker.tracker import FlightTracker

log = logging.getLogger("aircraft_tracker")

DEFAULT_MIN_INTERVAL_S = 300  # keeps raw snapshot volume reasonable for global polling
MAX_RATE_LIMIT_SLEEP_S = 3600
NETWORK_ERROR_SLEEP_S = 60


def safe_interval(bbox, authenticated: bool) -> int:
    """Shortest poll interval (rounded up to 30 s) that fits the daily credit budget."""
    budget = AUTHENTICATED_DAILY_CREDITS if authenticated else ANONYMOUS_DAILY_CREDITS
    seconds = 86400 * request_credit_cost(bbox) / budget
    return int(math.ceil(seconds / 30) * 30)


def parse_bbox(value: str | None):
    if not value:
        return None
    parts = [float(x) for x in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("bbox must be 'lamin,lomin,lamax,lomax'")
    return tuple(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--interval", type=int, default=None,
        help="seconds between polls (default: the shortest that fits your daily credits, min 300)",
    )
    parser.add_argument("--gap-minutes", type=int, default=15, help="minutes of silence before a flight is closed")
    parser.add_argument("--bbox", type=str, default=None, help="lamin,lomin,lamax,lomax to limit region")
    parser.add_argument("--raw-every", type=int, default=1, help="save a raw snapshot every N polls (1 = every poll)")
    parser.add_argument("--once", action="store_true", help="poll a single time and exit")
    parser.add_argument("--duration", type=int, default=None, help="stop after this many seconds")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    authenticated = bool(SETTINGS.client_id and SETTINGS.client_secret)
    if not authenticated:
        log.warning(
            "No OPENSKY_CLIENT_ID/SECRET set (anonymous mode, %d credits/day). "
            "See .env.example to register a free client for a higher quota.",
            ANONYMOUS_DAILY_CREDITS,
        )

    client = OpenSkyClient(client_id=SETTINGS.client_id, client_secret=SETTINGS.client_secret)
    tracker = FlightTracker(gap_seconds=args.gap_minutes * 60)
    bbox = parse_bbox(args.bbox)

    min_interval = safe_interval(bbox, authenticated)
    if args.interval is None:
        args.interval = max(DEFAULT_MIN_INTERVAL_S, min_interval)
        log.info("Polling every %d s", args.interval)
    elif args.interval < min_interval and not (args.once or args.duration):
        log.warning(
            "--interval %d uses %d credits/poll and will run out of daily credits after ~%.1f h; "
            "use --interval %d (or a smaller --bbox) to run all day.",
            args.interval, request_credit_cost(bbox),
            24 * args.interval / min_interval, min_interval,
        )

    stop = {"flag": False}

    def handle_sigint(signum, frame):
        log.info("Shutting down, flushing in-progress flights...")
        stop["flag"] = True

    signal.signal(signal.SIGINT, handle_sigint)
    signal.signal(signal.SIGTERM, handle_sigint)

    start_time = time.time()
    poll_count = 0

    try:
        while True:
            try:
                snapshot_time, states = client.get_states(bbox=bbox)
            except RateLimited as exc:
                wait = min(exc.retry_after or MAX_RATE_LIMIT_SLEEP_S, MAX_RATE_LIMIT_SLEEP_S)
                log.warning("OpenSky daily credits used up; sleeping %.0f s before retrying", wait)
                if args.once:
                    break
                time.sleep(wait)
                continue
            except requests.RequestException as exc:
                log.warning("Poll failed (%s); retrying in %d s", exc, NETWORK_ERROR_SLEEP_S)
                if args.once:
                    break
                time.sleep(NETWORK_ERROR_SLEEP_S)
                continue
            events = tracker.process_snapshot(states, snapshot_time)
            finished, stale_landings = tracker.sweep_stale(snapshot_time)
            events += stale_landings
            append_events(events)
            append_flights(finished)

            poll_count += 1
            if args.raw_every > 0 and poll_count % args.raw_every == 0:
                append_raw_snapshot(states, snapshot_time)

            log.info(
                "Poll #%d: %d aircraft seen, %d active flights tracked, %d closed, %d takeoff(s), %d landing(s)",
                poll_count, len(states), len(tracker.active), len(finished),
                sum(e.kind == "takeoff" for e in events), sum(e.kind == "landing" for e in events),
            )

            if args.once or stop["flag"]:
                break
            if args.duration and time.time() - start_time >= args.duration:
                break

            wake = time.time() + args.interval
            while not stop["flag"] and time.time() < wake:  # stop promptly on SIGINT/SIGTERM
                time.sleep(min(1.0, wake - time.time()))
            if stop["flag"]:
                break
    finally:
        remaining = tracker.flush_all()
        if remaining:
            log.info("Flushing %d in-progress flight(s) on exit", len(remaining))
            append_flights(remaining)


if __name__ == "__main__":
    sys.exit(main())
