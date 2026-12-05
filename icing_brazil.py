#!/usr/bin/env python3
"""Brazilian icing advisories compared with the global GFS model.

    python icing_brazil.py update 2026-12-04              # one day
    python icing_brazil.py update --last-days 30          # backfill (NOAA keeps 30 days of SIGMETs)
    python icing_brazil.py summary                        # per-FIR table over everything collected
    python icing_brazil.py case 2024-08-09T16:21 -22.96 -46.97 --fl 170 --label "PS-VPB"

`update` downloads the day's GFS grids (~90 s, ~3 MB kept), the Brazilian
icing SIGMETs (REDEMET with REDEMET_API_KEY in .env, otherwise NOAA's
relay) and pilot reports, and writes data/brazil/compare_*.csv.

`case` prints the GFS profile at a point and time, and the SIGMETs and
GAMETs valid there. GFS is on AWS from 2021; Brazilian SIGMETs older than
30 days need a REDEMET key (free: https://api-redemet.decea.mil.br/cadastro-api/).
See icing_analysis/brazil.py for the method.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys

import pandas as pd

from icing_analysis import brazil, gfs

log = logging.getLogger("icing_brazil")


def _days(args) -> list[dt.date]:
    today = dt.datetime.now(dt.timezone.utc).date()
    if args.last_days:
        return [today - dt.timedelta(days=k) for k in range(args.last_days, 0, -1)]
    start = dt.date.fromisoformat(args.day) if args.day != "yesterday" else today - dt.timedelta(days=1)
    end = dt.date.fromisoformat(args.end) if args.end else start
    return [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]


def update(args) -> int:
    failed = 0
    for day in _days(args):
        try:
            brazil.update_day(day, refresh=args.refresh)
        except Exception:
            log.exception("%s failed", day)
            failed += 1
    return 1 if failed else 0


def summary(args) -> int:
    start = dt.date.fromisoformat(args.start) if args.start else None
    firs = brazil.load_comparisons("firs", start)
    if firs.empty:
        print("Nothing yet: run `python icing_brazil.py update --last-days 30`.")
        return 1
    pd.set_option("display.width", 200)
    print(f"{firs['day'].nunique()} day(s), {firs['day'].min()} to {firs['day'].max()}; areas are time averages "
          "over the 3-hourly GFS snapshots\n")
    print(brazil.fir_summary(firs).to_string(index=False))
    sig = brazil.load_comparisons("sigmets", start)
    if len(sig):
        print(f"\nSIGMET x snapshot rows: {len(sig)}; median share of the SIGMET volume where the model has")
        print(f"  icing potential {sig['pct_potential'].median():.0f} %, supercooled liquid {sig['pct_slw'].median():.0f} %, "
              f">= 0.1 g/kg {sig['pct_slw_high'].median():.0f} %")
    rep = brazil.load_comparisons("reports", start)
    if len(rep):
        print("\nPilot reports with an icing group inside the Brazilian FIRs:")
        print(rep[["time_utc", "lat", "lon", "fl", "aircraft", "icing", "model"]].to_string(index=False))
    return 0


def case(args) -> int:
    when = dt.datetime.fromisoformat(args.time.replace("Z", "+00:00"))
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.timezone.utc)
    prof = brazil.point_profile(when, args.lat, args.lon)
    print(f"GFS 0.25 deg at {args.lat}, {args.lon}, valid {prof['valid_utc'].iloc[0]} (nearest 3-hourly time):\n")
    print(prof.drop(columns="valid_utc").to_string(index=False))
    if args.fl:
        k = gfs.level_index([args.fl * 100])[0]
        if k >= 0:
            print(f"\nNearest level to FL{args.fl:03d}: {gfs.LEVELS_HPA[k]} hPa -> {prof['model'].iloc[k]}")

    data = brazil.fetch_day(when.date())
    hits = brazil.sigmets_at(data, when, args.lat, args.lon)
    src = data.get("sigmet_source")
    print(f"\nIcing SIGMETs valid at {when:%Y-%m-%d %H:%MZ} containing the point "
          f"({src or 'no source: older than 30 days and no REDEMET_API_KEY'}): {len(hits)}")
    for s in hits:
        print(f"  {s['fir']} {s['series']} {s['severity']} {s['base_ft']:.0f}-{s['top_ft']:.0f} ft: {s['text']}")
    others = [s for s in data.get("sigmets", []) if s["valid_from"] <= when.timestamp() < s["valid_to"] and s not in hits]
    if others:
        print(f"Other Brazilian icing SIGMETs valid then: {', '.join(f'{s['fir']} {s['series']}' for s in others)}")
    gamets = [g for g in data.get("gamets", []) if g["valid_from"] <= when.timestamp() < g["valid_to"] and g["icing"]]
    for g in gamets:
        print(f"GAMET {g['fir']}: {' | '.join(g['icing'])}")

    if args.label:
        out = brazil.BR_DIR / f"case_{''.join(c if c.isalnum() else '_' for c in args.label)}.json"
        out.write_text(json.dumps({
            "label": args.label, "time_utc": when.isoformat(), "lat": args.lat, "lon": args.lon, "fl": args.fl,
            "profile": prof.to_dict("records"), "sigmet_source": src,
            "sigmets": [{k: v for k, v in s.items() if k != "polygons"} for s in hits],
            "gamets": gamets,
        }, indent=1, default=str))
        print(f"\nSaved {out}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("update", help="GFS grids + Brazilian messages + comparison")
    p.add_argument("day", nargs="?", default="yesterday", help="YYYY-MM-DD or 'yesterday'")
    p.add_argument("--end", help="last day of a range (inclusive)")
    p.add_argument("--last-days", type=int, help="the last N finished days")
    p.add_argument("--refresh", action="store_true", help="download the messages again")
    p.set_defaults(func=update)
    p = sub.add_parser("summary", help="per-FIR comparison over the collected days")
    p.add_argument("--start", help="first day YYYY-MM-DD")
    p.set_defaults(func=summary)
    p = sub.add_parser("case", help="GFS profile and advisories at one point and time")
    p.add_argument("time", help="UTC time, e.g. 2024-08-09T16:21")
    p.add_argument("lat", type=float)
    p.add_argument("lon", type=float)
    p.add_argument("--fl", type=int, help="flight level of interest, e.g. 170")
    p.add_argument("--label", help="save the result as data/brazil/case_<label>.json")
    p.set_defaults(func=case)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
