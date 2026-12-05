#!/usr/bin/env python3
"""Long-term icing record and G-AIRMET verification, comparable with NOAA
Technical Memorandum OAR GSD-50 (Wandishin & Etherton 2013, Jan-Mar 2013).

    python icing_history.py backfill --start 2016-01     # download (resumable, ~1.5 h)
    python icing_history.py verify                       # score every G-AIRMET forecast
    python icing_history.py report                       # tables + CSVs in data/history/

PIREPs come from the Iowa Environmental Mesonet archive (whole period);
G-AIRMETs only exist in the archive from 3 March 2021, so verification
starts there. See icing_analysis/history.py for the method.
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys

import pandas as pd

from icing_analysis import history as h

GSD50 = {  # read from GSD-50 section 5 / Fig. 5.17 (G-AIRMET, Jan-Mar 2013)
    0: {"POD": 0.60, "POFD": 0.40},
    12: {"POD": 0.50, "POFD": None},
}
COUNTS = ["hits", "misses", "false_alarms", "correct_no"]


def _month(s: str) -> dt.date:
    return dt.datetime.strptime(s, "%Y-%m").date()


def report() -> None:
    path = h.HISTORY_DIR / "gairmet_verification.parquet"
    if not path.exists():
        print("Run `python icing_history.py verify` first.")
        sys.exit(1)
    v = pd.read_parquet(path)
    v["year"] = v["cycle"].dt.year
    v["month"] = v["cycle"].dt.strftime("%Y-%m")
    v["jfm"] = v["cycle"].dt.month.isin([1, 2, 3])

    def table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        t = df.groupby(by)[COUNTS].sum().pipe(h.scores)
        t["volume_pct"] = df.groupby(by)["volume_pct"].mean()
        t["forecasts"] = df.groupby(by).size()
        return t.reset_index()

    by_year_lead = table(v, ["year", "lead_h"])
    jfm = table(v[v["jfm"]], ["year", "lead_h"])
    monthly = table(v, ["month", "lead_h"])
    by_lead = table(v, ["lead_h"])
    out = h.HISTORY_DIR
    by_year_lead.to_csv(out / "gairmet_scores_by_year_lead.csv", index=False)
    jfm.to_csv(out / "gairmet_scores_jan_mar_by_year_lead.csv", index=False)
    monthly.to_csv(out / "gairmet_scores_monthly_by_lead.csv", index=False)

    first, last = v["cycle"].min().date(), v["cycle"].max().date()
    clim = h.pirep_climatology(dt.date(2016, 1, 1), last)
    clim.to_csv(out / "pirep_icing_climatology_monthly.csv", index=False)

    fmt = {"POD": "{:.2f}", "POFD": "{:.2f}", "PSS": "{:.2f}", "volume_pct": "{:.1f}"}
    with pd.option_context("display.width", 200):
        print(f"\nG-AIRMET icing vs PIREPs, {first} -> {last} (regular issuances, +/-30 min, MOG = light-moderate+)")
        print("\nAll seasons, by lead:")
        print(by_lead[["lead_h", "forecasts", *COUNTS, "POD", "POFD", "PSS", "volume_pct"]].to_string(index=False, formatters={k: v.format for k, v in fmt.items()}))
        print("\nJanuary-March only (GSD-50's season), lead 0 h and 12 h, by year:")
        sub = jfm[jfm["lead_h"].isin([0, 12])]
        print(sub[["year", "lead_h", "forecasts", "POD", "POFD", "PSS", "volume_pct"]].to_string(index=False, formatters={k: v.format for k, v in fmt.items()}))
        print("\nGSD-50 (Jan-Mar 2013) for G-AIRMETs: POD ~0.60 at 0 h, ~0.50 at 12 h; POFD ~0.40 ('fairly low skill').")
        yearly = clim.assign(year=clim["month"].str[:4]).groupby("year")[["reports", "no_icing", "trace_light", "mog", "severe"]].sum()
        yearly["mog_share"] = (yearly["mog"] / (yearly["reports"] - yearly["no_icing"])).round(3)
        print("\nIcing-related PIREPs over the contiguous US, by year:")
        print(yearly.to_string())
    print(f"\nCSVs written to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill", help="download PIREPs and G-AIRMETs month by month (cached, resumable)")
    b.add_argument("--start", default="2016-01", help="first month, YYYY-MM")
    b.add_argument("--end", default=None, help="last month, YYYY-MM (default: this month)")
    b.add_argument("--refresh", action="store_true")
    v = sub.add_parser("verify", help="score every regular G-AIRMET forecast against PIREPs")
    v.add_argument("--refresh", action="store_true", help="recompute all months")
    v.add_argument("--workers", type=int, default=4, help="months scored in parallel (default 4)")
    sub.add_parser("report", help="summary tables and CSVs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    today = dt.date.today()
    if args.cmd == "backfill":
        h.backfill(_month(args.start), _month(args.end) if args.end else today, refresh=args.refresh)
    elif args.cmd == "verify":
        res = h.verify_all(h.GAIRMET_ARCHIVE_START, today, refresh=args.refresh, workers=args.workers)
        print(f"{len(res)} forecast(s) verified")
    else:
        report()


if __name__ == "__main__":
    sys.exit(main())
