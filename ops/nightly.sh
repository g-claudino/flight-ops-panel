#!/usr/bin/env bash
# Nightly job (run by flight-nightly.timer shortly after 00:00 UTC):
#   1. analyse yesterday (UTC): takeoffs/landings, crosswind, icing, verification
#   2. refresh the long-term icing record for the current month
#   3. export the site data and push docs/ to GitHub Pages
# Each step runs even if an earlier one fails; the job exits non-zero if any failed.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
DAY=$(date -u -d yesterday +%F)
failed=0
step() { echo "== $*"; "$@" || { echo "!! failed: $*"; failed=1; }; }

step "$PY" build_day.py "$DAY"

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
