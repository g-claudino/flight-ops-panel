#!/usr/bin/env bash
# Nightly job (run by flight-nightly.timer shortly after 00:00 UTC):
#   1. analyse yesterday (UTC): GFS icing grids + Brazilian SIGMET comparison,
#      takeoffs/landings, crosswind, icing, verification
#   2. pack finished days of raw snapshots into one compressed file per day
#   3. refresh the long-term icing record for the current month
#   4. export the site summaries and push docs/ to GitHub Pages
# Each step runs even if an earlier one fails; the job exits non-zero if any failed.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
DAY=$(date -u -d yesterday +%F)
failed=0
step() { echo "== $*"; "$@" || { echo "!! failed: $*"; failed=1; }; }

# Global GFS icing grids for the day first (build_day.py uses them for the
# model exposure of every flight), then Brazilian SIGMETs vs the model.
step "$PY" icing_brazil.py update "$DAY"
step "$PY" build_day.py "$DAY"
# Compress every finished day of raw snapshots into data/raw/DAY.parquet
# (lossless, ~3.5x smaller); today's day keeps its per-poll files.
step "$PY" pack_raw.py

# Long-term icing record: re-download this month; in the first days of a month
# also last month, whose final days were still missing.
START=$(date -u +%Y-%m)
if [ "$(date -u +%d)" -le 3 ]; then
    START=$(date -u -d "$(date -u +%Y-%m-01) -1 day" +%Y-%m)
    rm -f "data/history/verified/$START.parquet"
fi
step "$PY" icing_history.py backfill --start "$START" --refresh
step "$PY" icing_history.py verify
step "$PY" icing_history.py report >/dev/null

step "$PY" export_site.py --last-days 90
git add docs
if ! git diff --cached --quiet -- docs; then
    step git commit -q -m "Data update $DAY" -- docs
    step git push -q origin HEAD
else
    echo "== site data unchanged"
fi
exit $failed
