# Aircraft Data Science

Three independent data collectors, each writing into its own `data/` subfolder:

- **`aircraft_tracker/`** — logs every flight seen globally (or in a region
  you choose), day by day, via the [OpenSky Network](https://opensky-network.org/)
  API. See below.
- **`metar_tracker/`** — pulls airport weather observations (METARs) from
  NOAA's free [Aviation Weather Data API](https://aviationweather.gov/data/api/).
- **`accidents_tracker/`** — scrapes [BEA](https://bea.aero/)'s public
  "notified events" (accidents/incidents) search, worldwide, not just France.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
```

---

## 1. Flight tracker (OpenSky)

Anonymous access works out of the box with 400 request-credits/day. A
global poll costs 4 credits and a box of 25 sq° or less costs 1, so
anonymous global tracking allows one poll every ~15 minutes. With a free
account you get 4000 credits/day:

1. Register at <https://opensky-network.org> and confirm your email.
2. Log in, open your account page and create an **API client**. Copy the
   client id and secret.
3. `cp .env.example .env` and fill in `OPENSKY_CLIENT_ID` / `OPENSKY_CLIENT_SECRET`.
4. Run `python main.py --once`. The "anonymous mode" warning should be gone.

If `--interval` is left out, `main.py` picks the shortest interval that fits
your daily credits (at least 5 minutes). If the credits run out anyway,
it sleeps until OpenSky allows requests again instead of crashing.

### Running

```bash
# Continuous polling at the safe default (anonymous + global: every 15 min)
python main.py

# With an authenticated client, poll more often
python main.py --interval 90

# Limit to a region: lamin,lomin,lamax,lomax (here, roughly Brazil)
python main.py --bbox="-34,-74,5,-34"

# One-off poll, e.g. for a cron job
python main.py --once
```

Stop with Ctrl+C — in-progress flights are flushed to disk before exit.

#### How "flights" are derived

There's no single global feed of flight plans; OpenSky only reports where
each aircraft (by ICAO24 address) is *right now*. This tracker polls that
feed repeatedly and treats consecutive sightings of the same aircraft as one
flight, closing it out once the aircraft hasn't been seen for
`--gap-minutes` (default 15). A flight record captures first/last
position, altitude range, callsign, origin country, and duration.

Shorter poll `--interval` gives more accurate flight boundaries and
altitude/track detail, at the cost of more API credits.

### Output

- `data/flights/flights_YYYY-MM-DD.csv` — one row per flight, keyed by the
  UTC date it started. This is the main dataset for analysis.
- `data/takeoffs/takeoffs_YYYY-MM-DD.csv` — detected takeoffs: either an
  on-ground → airborne transition between two polls (`ground_to_air`) or an
  aircraft first seen low and climbing (`first_seen_climbing`).
- `data/landings/landings_YYYY-MM-DD.csv` — detected landings: an airborne →
  on-ground transition (`air_to_ground`) or a flight whose last sighting was
  low and descending (`last_seen_descending`; receivers often lose aircraft on
  short final). Rebuild both from raw snapshots with
  `python extract_events.py YYYY-MM-DD`.
- `data/raw/YYYY-MM-DD/snapshot_HHMMSS.parquet` — raw state-vector snapshots
  of the day being collected, one file per poll (controlled by `--raw-every`).
  Takeoffs/landings, flights and icing trajectories are all rebuilt from them.
- `data/raw/YYYY-MM-DD.parquet` — a finished day packed into one file by
  `python pack_raw.py` (run nightly). Lossless: rows sorted by aircraft and
  time, positions/altitudes/speeds stored as scaled integers, zstd
  compressed, about 3.5x smaller. The packed file is read back and compared
  value by value before the per-poll files are deleted. Every script reads
  both forms (`aircraft_tracker/raw_store.py`).

### Analysis

```bash
python analyze_day.py 2026-09-27
```

Or load directly in pandas/Jupyter:

```python
import pandas as pd
df = pd.read_csv("data/flights/flights_2026-09-27.csv")
```

---

## 2. METAR weather (NOAA)

No signup needed — NOAA's Data API is free and open. Rate limit is 100
requests/minute, and historical lookback tops out at 15 days per NOAA's
retention window.

```bash
# One-off pull of the last 2 hours for a few airports
python fetch_metar.py --stations KJFK,LFPG,EGLL --once

# Continuous polling every 30 minutes (METARs are issued ~hourly)
python fetch_metar.py --stations KJFK,LFPG,EGLL --interval 1800

# Backfill as much history as the API allows (up to 15 days back)
python fetch_metar.py --stations KJFK --hours 360 --once
```

Output: `data/metar/metar_YYYY-MM-DD.csv`, one row per station observation,
including the raw METAR string (`rawOb`) alongside parsed fields (temp,
dewpoint, wind, visibility, altimeter, sky condition text, etc.).

Cross-referencing with the flight tracker: match on ICAO airport code and
nearest `obsTime` to a flight's departure/arrival estimate.

---

## 2b. Crosswind at takeoff and landing (flights × METAR)

```bash
python analyze_crosswind.py 2026-12-03                       # default: flag >= 10 kt
python analyze_crosswind.py 2026-12-03 --threshold 15 --min-confidence high
python analyze_crosswind.py 2026-12-03 --kind landing
```

**Compared with the maximum demonstrated crosswind:** the panel divides each
event's crosswind by its aircraft type's maximum demonstrated crosswind, or by
Boeing's guideline where no demonstrated value is published, from
`crosswind_analysis/max_demonstrated_crosswind.csv`. When the reference
includes gusts, the gust crosswind is used. They are not operating limits.

Each row has a `source_type`:
- **`TCDS`:** read from a type certificate data sheet (UK CAA copies of
  EASA TCDS). Few types publish the value there: of 40 TCDS checked, only the
  A340 (UK.TC.A.00156) and the Dornier 228 (EASA.A.359) do. Most, like the
  A330's (UK.TC.A.00044), say "refer to approved Aeroplane Flight Manual".
- **`secondary`:** AFM/FCOM/POH values as quoted in accident reports and
  pilot references.
- **`assumed`:** copied from a sibling variant.

Tick "TCDS-sourced references only" in either panel to restrict the comparison
to TCDS values. Replace the other rows with AFM figures when you have access
to them.

Output: `data/crosswind/crosswind_takeoffs_DATE.csv` and
`crosswind_landings_DATE.csv`. Landings use the same steps; an aircraft last
seen descending is matched to the airport ahead of it where a 3° glide path
from its height would end, and the runway comes from the landing rollout or
final-approach track.

For each detected takeoff it:

1. Finds the departure airport (nearest airport to the last on-ground
   position, or to the first low climbing position) using
   [OurAirports](https://ourairports.com/data/) data, downloaded once into
   `data/reference/` (~17 MB, refreshed monthly).
2. Picks the runway end whose heading best matches the aircraft's track —
   the on-ground track if it was caught on the takeoff roll (>50 kt),
   otherwise the first airborne track.
3. Takes the latest METAR at that airport issued up to 90 min before
   takeoff, and computes crosswind / headwind (negative = tailwind) / gust
   crosswind on that runway. Variable winds (`VRB`, `180V250`) get a
   worst-case `max_crosswind_kt`.

**Accuracy depends heavily on poll rate.** At the default 5-minute global
interval, most aircraft are already several km out and turning by the
first airborne sample, so the runway guess is often unreliable — check
`runway_confidence` (`high` / `medium` / `low`) and `track_runway_diff_deg`.
For a real crosswind study, poll a small region often, e.g. with a free
OpenSky account (a box ≤ 25 sq° costs 1 credit, so 4000 polls/day):

```bash
python main.py --bbox="50.9,-1.0,52.1,0.8" --interval 22   # London airports
```

Other caveats: METAR wind is a 2-minute (10-minute in some regions) mean
at the observation time, not the wind at the exact moment of rotation;
parallel runways (27L/27R) can't be told apart by heading, which doesn't
change the crosswind; runways with `runway_heading_source = ident_magnetic`
only have a runway number (magnetic), so their heading may be off by the
local magnetic declination; METARs older than 15 days must come from the
local cache built by `fetch_metar.py`.

---

## 2c. Icing exposure (trajectories × icing reports)

```bash
python analyze_icing.py 2026-12-04              # all evidence sources
python analyze_icing.py 2026-12-04 --no-model   # reports/advisories only
```

ADS-B can't show whether an aircraft actually picked up ice, so this flags
flights that flew **through airspace where icing was reported or likely**.
It uses the raw snapshots in `data/raw/DATE` and these evidence sources:

| kind | source | coverage | meaning |
|---|---|---|---|
| `area` | International icing SIGMETs | worldwide | severe icing forecast/observed in a polygon, altitude band and time window |
| `area` | US SIGMET/AIRMET, G-AIRMET | USA | moderate or severe icing areas (G-AIRMET snapshots, each valid ±1.5 h) |
| `report` | PIREPs / AIREPs with icing | mostly N. America | a pilot reported icing at that point, level and time |
| `model` | NOAA GFS 0.25° grids (Open-Meteo if no grid for the day) | worldwide, every flight | supercooled (−20…0 °C) and near-saturated (RH ≥ 85 %) air at flight level, i.e. *potential* icing; labelled "supercooled liquid" where the model also has cloud water |

Matching rules:
- **area:** the position is inside the polygon, between its base and top,
  during its validity time.
- **report:** within 40 km (`--pirep-radius-km`) and ±60 min of the report,
  and in the reported icing layer ±1000 ft (or ±2000 ft of the reporting
  aircraft's level if no layer is given).
- **possible reporter:** a flight within 10 km, 10 min and 1000 ft of a
  report is flagged `possible_reporter`. It may be the aircraft that filed
  it; compare `pirep_aircraft_type`.

Positions are interpolated every 2 min (`--step`) between polls, so that
long poll intervals don't skip over small areas.

Output:
- `data/icing/icing_exposures_DATE.csv`: one row per flight × evidence,
  with entry/exit time, altitudes and the raw SIGMET/PIREP text.
- `data/icing/icing_flights_DATE.csv`: one row per flight, ranked by
  severity (1 trace … 4 moderate … 6 severe; 0 = model only).

Caveats:
- NOAA keeps reports for ~15 days. Run the analysis within that window; the
  reports are then cached in `data/icing_wx/`.
- PIREPs are dense over the US and sparse elsewhere. Outside the US, mostly
  SIGMETs and the model apply.
- The model rule over-flags a lot: treat it as "conditions allowed icing",
  never as an encounter.
- With a GFS grid for the day (`python icing_brazil.py update DAY`, run
  first by the nightly job), every position of every flight is checked, with
  no cap. Without one, Open-Meteo is used: free for non-commercial use, one
  request per 0.5° cell, capped by `--model-max-locations` (default 1000).
- Altitudes are barometric and SIGMET levels are flight levels, which is
  consistent above the transition altitude and approximate below it.

### Forecast vs observed icing

```bash
python verify_icing.py 2026-12-04              # verify one day
python verify_icing.py 2026-12-01 2026-12-31   # sum already-verified days
```

This scores icing advisories against pilot reports, following the NCAR/NOAA
method (Brown et al., 1997, *Weather and Forecasting* 12, 890–914):

- **PODy:** share of icing reports (light or worse) inside a valid advisory
  at their reported level. **PODy MOD+** counts only moderate-or-greater reports.
- **PODn:** share of "no icing" (NEG) reports outside every advisory.
- **TSS** = PODy + PODn − 1.
- **POFD / PSS (MOG):** the NOAA GSD-50 scoring (Wandishin & Etherton, 2013),
  which directly verified G-AIRMETs against PIREPs. A lighter-than-moderate
  or no-icing report inside the advisory counts as a false alarm, and
  PSS = PODy MOD+ − POFD. GSD-50 found that G-AIRMETs capture ~60% of
  moderate-or-greater reports (0-h lead, ~50% at 12 h) with POFD ~0.40.
- **Area / airspace covered %:** how much of the contiguous US (surface–FL300)
  the product covered, time-averaged. A product that covered everything would
  score PODy = 1, so always read PODy together with coverage. Pilots must report
  icing but rarely report its absence, so the false-alarm ratio can't be
  estimated from PIREPs.

Products: G-AIRMET, US SIGMET/AIRMET, both combined, international SIGMETs
(scored with non-US reports), and the model as a baseline: the GFS T/RH rule
and GFS supercooled liquid (US reports; Open-Meteo's T/RH rule when there is
no GFS grid). On 4 Dec 2026 the GFS T/RH rule scored PODy 0.52 / TSS 0.34
against 0.47 / 0.25 for G-AIRMETs, while the supercooled-liquid flag caught
only 11 % of icing reports: model cloud water is too sparse to stand alone.
`build_day.py` runs this automatically. Results go to
`data/icing/icing_verification_DATE.csv`, with one row per PIREP in
`icing_verification_pireps_DATE.csv`.

### Long-term record: G-AIRMETs vs pilot reports since 2021

```bash
python icing_history.py backfill --start 2016-01   # ~1.5-2 h, resumable, ~260 MB in data/history/
python icing_history.py verify                     # scores every forecast (parallel, cached per month)
python icing_history.py report                     # tables + CSVs
```

This reproduces the G-AIRMET verification in NOAA Technical Memorandum OAR
GSD-50 (Wandishin & Etherton, 2013, Jan–Mar 2013) over several years:
- **Forecasts:** regular issuances only (03/09/15/21 UTC cycles), leads 0–12 h;
  amendments and outlooks are excluded.
- **Matching:** PIREPs over the contiguous US within ±30 min of each valid time.
- **Contingency:** a hit is a moderate-or-greater report inside the polygon and
  its altitude band; a false alarm is a lighter or no-icing report inside.
  "Light-moderate" counts as moderate-or-greater, following GSD-50 Table 2.2.
- **Freezing-level bases:** ~60% of G-AIRMETs have one, resolved from the
  freezing-level contours in the same product.

Data comes from the Iowa Environmental Mesonet archives. PIREPs go back
before 2016; the G-AIRMET XML archive starts on 3 March 2021, so scores
start there. The panels' **Icing history** tab shows the results.

### Brazil: DECEA icing SIGMETs vs the global GFS model

```bash
python icing_brazil.py update --last-days 30    # backfill (NOAA keeps 30 days of SIGMETs)
python icing_brazil.py update 2026-12-04        # one day (the nightly job runs yesterday)
python icing_brazil.py summary                  # per-FIR table over everything collected
python icing_brazil.py case 2024-08-09T16:21 -22.96 -46.97 --fl 170 --label "Vinhedo 2024-08-09"
```

US-style icing products (G-AIRMETs, dense PIREPs) don't exist for Brazil, so
this compares the two sources that do:

- **Brazilian icing SIGMETs** (severe icing) for the five FIRs (SBAZ, SBBS,
  SBCW, SBRE, SBAO), issued by DECEA. With `REDEMET_API_KEY` in `.env` they
  come from the REDEMET API, with full history and GAMETs (low-level area
  forecasts with moderate icing, kept as text). Request a free key at
  <https://api-redemet.decea.mil.br/cadastro-api/>. Without a key, NOAA's
  international SIGMET feed is used: it relays the same messages but keeps
  only 30 days.
- **GFS** (`icing_analysis/gfs.py`): NOAA's global model at 0.25°, read
  from the public AWS archive (2021 onwards), every 3 h (analysis or 3-h
  forecast of the latest cycle). Only temperature, humidity and cloud water at
  17 levels (1000–300 hPa) are downloaded, via HTTP byte ranges (about 200 MB
  and 90 s per day). They are reduced to an icing code per grid point and
  level: T/RH potential, supercooled liquid (≥ 0.01 g/kg) or ≥ 0.1 g/kg. The
  result is kept as `data/gfs_icing/gfs_icing_DAY.npz` (about 3 MB/day, about
  1 GB/yr). Pressure levels become flight levels through the standard
  atmosphere, as flight levels and ADS-B barometric altitude are.

Every 3 h, per SIGMET: the share of its volume (polygon × its levels) where
the model has icing potential or supercooled liquid. Per FIR: the area with
model supercooled liquid, the area under SIGMETs, and their overlap. Output is
in `data/brazil/compare_{sigmets,firs,reports}_DAY.csv`, shown in the panels'
**Brazil icing** tab.

Read it as agreement, not skill: neither source is the truth. Pilot reports
with an icing group are rare over Brazil (few reach NOAA), and they are listed
with the model's value. In the tropics most icing is in convective cloud,
which is warned for by thunderstorm (TS) SIGMETs, not icing SIGMETs. FIR
outlines come from the VATSIM community's
[VAT-Spy data](https://github.com/vatsimnetwork/vatspy-data-project) (CC BY-SA
4.0), stored as `data/reference/fir_boundaries.geojson`. They are close to,
but not, the official AIP.

`case` prints the full GFS profile (T, RH, cloud water) at a point and time,
plus the SIGMETs and GAMETs valid there. For older dates that needs the
REDEMET key; GFS goes back to 2021. With `--label` it is saved and shown on
the panels.

---

## 2d. Daily build and interactive panel

Process each finished day once (within 15 days, while NOAA still has the
METARs and pilot reports), e.g. from cron shortly after midnight UTC:

```bash
python build_day.py yesterday      # events -> crosswind (takeoff + landing) -> icing
```

Then open the panel (a local web app):

```bash
streamlit run dashboard.py
```

Filter by period, manufacturer, aircraft type, registration country, airport
country, specific aircraft (registration · type · ICAO24) and callsign. It
shows takeoff/landing counts, average crosswind at takeoff and landing,
strong-crosswind share, icing encounters and average flight duration, over
time and broken down by manufacturer, type, country, operator, aircraft or
airport.

- Manufacturer/type/registration come from the
  [OpenSky aircraft database](https://opensky-network.org/datasets/metadata/)
  (~110 MB download once, cached as `data/reference/aircraft_db.parquet`).
- **Flight duration** is takeoff → landing for flights where both were
  observed; otherwise the panel falls back to first-to-last sighting.
- **Icing encounters** count flights through icing SIGMET/AIRMET areas or
  near icing pilot reports; model-only potential is shown separately.

**Glossary:** a Glossary tab (panel and site, and an optional PDF section)
explains the acronyms and scores: POD, POFD, PSS, TSS, MOG, SIGMET, G-AIRMET,
PIREP, METAR, TCDS, AFM/FCOM and so on. The list lives in
`panel/glossary.py` and is exported to `docs/data/glossary.json`.

**PDF report:** the **Export PDF report** button (top of the sidebar here, top
right on the public site) lets you tick the sections to include: Summary,
Over time, Crosswind, Icing, Flight duration and Breakdown. The report
always uses the filters currently applied, and the title, filters and data
sources are always included. Locally it's built with fpdf2 and vl-convert;
on the public site, in the browser with jsPDF.

### Public version (GitHub Pages)

`docs/index.html` is the public version of the panel, computed in the
browser and published at <https://g-claudino.github.io/flight-ops-panel/>.
To keep it small with global data, it is built from **daily summaries**
rather than one row per flight:

- takeoffs/landings counted per airport, manufacturer, type, registration
  country, operator and runway confidence, with crosswind sum/max and a
  1-kt crosswind histogram (so the threshold slider and categories work);
  the same groups carry the comparison with the maximum demonstrated
  crosswind;
- routes (takeoff → landing) with their durations, icing counts and tracked
  flights, per aircraft type/manufacturer/registration country;
- events listed individually only when notable: crosswind ≥ 15 kt or ≥ 50%
  of the type's maximum demonstrated, and icing encounters (up to 1,000 a
  day, most severe first).

Filters: period, manufacturer, type, registration country, takeoff and
landing airport country, runway confidence. The specific-aircraft and
callsign filters exist only in the local panel (`dashboard.py`), which
keeps every row. To update the site after processing new days:

```bash
python export_site.py --last-days 90   # writes docs/data/
git add docs && git commit -m "Update site data" && git push
```

Everything in `docs/data/` is public (including the callsigns and
registrations of the notable events). Raw data in `data/` is never committed.

### Running it unattended (systemd user units)

`ops/` holds two user-level systemd units:

- `flight-tracker.service`: runs `main.py --interval 100` around the clock
  (global, authenticated: 3,456 of the 4,000 daily credits) and restarts it
  if it stops.
- `flight-nightly.timer`: at 00:45 UTC it runs `ops/nightly.sh`. That
  downloads yesterday's GFS icing grids and compares them with the Brazilian
  SIGMETs (`icing_brazil.py`), rebuilds yesterday from the raw snapshots (events and flights), runs
  crosswind, icing and verification, packs the finished raw days
  (`pack_raw.py`), refreshes this month of the icing history, exports the
  last 90 days to `docs/data/` and pushes `docs/`.

```bash
cp ops/*.service ops/*.timer ~/.config/systemd/user/ && systemctl --user daemon-reload
systemctl --user enable --now flight-tracker.service flight-nightly.timer
journalctl --user -u flight-tracker -f          # live tracker log
journalctl --user -u flight-nightly -n 100      # last nightly run
```

User units stop when you log out. To keep them running without a login
session, enable lingering with `loginctl enable-linger $USER` (enabled on
this machine). Global polling writes about 300 MB of per-poll snapshots a
day; packed, a finished day takes about 85 MB (roughly 30 GB a year).

---

## 3. Accident reports (BEA)

[BEA](https://bea.aero/) (France's aviation accident investigation bureau)
doesn't publish an official API or bulk dataset for its "notified events"
database — this scrapes the same public search results a browser gets, so
**treat it as a best-effort starting point, not a stable integration**; it
can break if BEA changes their site. See `accidents_tracker/bea_client.py`
for exactly how it works (it drives their real search form and follows
real pagination links rather than guessing URLs).

The database itself is global — BEA tracks notified events from many
countries' investigation authorities (NTSB, BFU, CENIPA, etc.), not just
France.

```bash
# All notified events in 2024-2025
python fetch_bea_accidents.py --year-from 2024 --year-to 2025

# Filter by registration/location text, capped to 3 pages (useful for testing)
python fetch_bea_accidents.py --year-from 2026 --year-to 2026 --subject F-GX --max-pages 3
```

Output: `data/accidents/bea_events_{year_from}_{year_to}.csv`, one row per
event, with columns including `event_date`, `event_type` (Accident /
Incident / Serious incident), `aircraft_category`, `operation_type`,
`responsable_entity`, `operator`, `description`, and `detail_url` (link to
BEA's full write-up).

The filter only has year-level granularity server-side (BEA's own search UI
is a year-range slider); filter further on `event_date` client-side in
pandas if you need a specific day range. Be polite with `--delay` (default
1s between page requests) — this endpoint is not designed for bulk/high
frequency use.
