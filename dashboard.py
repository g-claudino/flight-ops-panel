"""Interactive panel over everything collected and analysed so far.

    streamlit run dashboard.py

Pick a period plus any mix of manufacturer, aircraft type, registration
country, airport country, specific aircraft and callsign. It shows takeoff
and landing counts, average crosswind at takeoff and landing, icing
encounters and average flight duration. Days only appear once they have
been processed with build_day.py.
"""
from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from panel.data import CONFIDENCE_ORDER, UNKNOWN, Filters, data_signature, load_all
from panel.glossary import as_rows as glossary_rows
from panel.report import SECTIONS, ChartItem, ReportContent, TableItem, build_pdf
from icing_analysis import brazil
from icing_analysis.history import GSD50_REFERENCE, HISTORY_DIR, load_history, summarize
from icing_analysis.verification import COUNT_COLUMNS, scores as verification_scores

st.set_page_config(page_title="Flight Ops Panel", page_icon="✈️", layout="wide")

SEVERITY = {0: "potential (model)", 1: "trace", 2: "light", 3: "light-moderate", 4: "moderate", 5: "moderate-severe", 6: "severe"}
CATEGORY_ORDER = ["negligible (<5 kt)", "light (5-10 kt)", "moderate (10-15 kt)", "strong (15-20 kt)", "very strong (>=20 kt)"]
EVENT_LABEL = {"takeoff": "Takeoff", "landing": "Landing"}


def _is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except AttributeError:
        return False


DARK = _is_dark()
# Categorical slots 1-2 (validated for CVD in both modes); icing uses slot 7.
EVENT_COLORS = ["#3987e5", "#d95926"] if DARK else ["#2a78d6", "#eb6834"]
ICING_COLOR = "#9085e9" if DARK else "#6250d6"
# Categorical slots 1-3 for score series (POD, POFD, PSS) and report classes.
SCORE_COLORS = ["#3987e5", "#d95926", "#199e70"] if DARK else ["#2a78d6", "#eb6834", "#1baf7a"]
EVENT_SCALE = alt.Scale(domain=["Takeoff", "Landing"], range=EVENT_COLORS)


@st.cache_data(show_spinner="Loading flight data…")
def get_data(signature: tuple):
    return load_all()


def fmt_duration(minutes) -> str:
    if minutes is None or pd.isna(minutes):
        return "–"
    h, m = divmod(int(round(minutes)), 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def fmt_kt(value) -> str:
    return "–" if value is None or pd.isna(value) else f"{value:.1f} kt"


def bucket(times: pd.Series, grain: str) -> pd.Series:
    naive = times.dt.tz_convert("UTC").dt.tz_localize(None)
    if grain == "Week":
        return naive.dt.to_period("W-SUN").dt.start_time
    if grain == "Month":
        return naive.dt.to_period("M").dt.start_time
    return naive.dt.floor("D")


def period_label(p: pd.Series, grain: str) -> pd.Series:
    return p.dt.strftime("%Y-%m" if grain == "Month" else "%Y-%m-%d")


def period_axis(n_periods: int) -> alt.Scale:
    return alt.Scale(paddingInner=0.3, paddingOuter=0.2)


def show_bars(chart: alt.Chart, n_groups: int, px_per_group: int = 200, key: str = "", title: str = "") -> None:
    """Keep bars thin when only a few groups are shown: cap the chart width
    instead of stretching a handful of bars across the page."""
    if key:
        REPORT.charts[key] = ChartItem(title, chart, n_groups=n_groups, px_per_group=px_per_group)
    if n_groups * px_per_group < 900:
        st.altair_chart(chart.properties(width=max(n_groups * px_per_group, 240)), width="content")
    else:
        st.altair_chart(chart, width="stretch")


def with_aircraft(df: pd.DataFrame, aircraft: pd.DataFrame) -> pd.DataFrame:
    cols = ["icao24", "registration", "manufacturer", "typecode", "model", "operator", "origin_country"]
    extra = [c for c in cols if c not in df.columns or c == "icao24"]
    return df.merge(aircraft[extra], on="icao24", how="left")


data = get_data(data_signature())
time_range = data.time_range()
if time_range is None:
    st.title("✈️ Flight Ops Panel")
    st.info(
        "No analysed data yet. Collect with `python main.py`, then process each day with "
        "`python build_day.py YYYY-MM-DD`, and reload this page."
    )
    st.stop()

aircraft = data.aircraft

# ---------------------------------------------------------------- filters
with st.sidebar:
    pdf_slot = st.container()  # PDF export, filled at the end once every section has been built
    st.header("Filters")
    first_day, last_day = time_range[0].date(), time_range[1].date()
    period = st.date_input("Period (UTC)", value=(first_day, last_day), min_value=first_day, max_value=last_day)
    start_day, end_day = (period[0], period[-1]) if isinstance(period, (tuple, list)) and period else (first_day, last_day)
    grain = st.radio("Group charts by", ["Day", "Week", "Month"], horizontal=True)

    manufacturers = st.multiselect("Manufacturer", sorted(aircraft["manufacturer"].unique()))
    pool = aircraft[aircraft["manufacturer"].isin(manufacturers)] if manufacturers else aircraft
    typecodes = st.multiselect("Aircraft type (ICAO code)", sorted(pool["typecode"].unique()))
    reg_countries = st.multiselect("Registration country", sorted(aircraft["origin_country"].unique()))
    events_all = data.events
    takeoff_countries = st.multiselect(
        "Takeoff airport country",
        sorted(events_all.loc[events_all["event"] == "takeoff", "airport_country"].dropna().unique()),
        help="Keeps takeoffs from airports in these countries. Landings, icing and flights are limited to "
             "the aircraft that took off there (unless a landing country is also chosen).",
    )
    landing_countries = st.multiselect(
        "Landing airport country",
        sorted(events_all.loc[events_all["event"] == "landing", "airport_country"].dropna().unique()),
        help="Keeps landings at airports in these countries. With a takeoff country too, takeoff → landing "
             "flights must go from one to the other.",
    )
    if typecodes:
        pool = pool[pool["typecode"].isin(typecodes)]
    if reg_countries:
        pool = pool[pool["origin_country"].isin(reg_countries)]
    labels = dict(zip(pool["icao24"], pool["label"]))
    picked = st.multiselect(
        "Specific aircraft", sorted(labels, key=labels.get), format_func=labels.get,
        help="Registration · type · ICAO24 transponder address. Type to search.",
    )
    callsign = st.text_input("Callsign contains", placeholder="e.g. UAL, JAL39")

    st.divider()
    st.subheader("Crosswind settings")
    min_conf = st.select_slider(
        "Minimum runway confidence", CONFIDENCE_ORDER, value="medium",
        help="How sure we are about which runway was used. Low-confidence events are left out of crosswind averages.",
    )
    threshold = st.slider("Strong crosswind from (kt)", 5, 30, 10)
    tcds_only = st.checkbox(
        "TCDS-sourced references only", value=False,
        help="Compare only against maximum demonstrated crosswinds published in a type certificate data sheet. "
             "Most types' TCDS just refer to the flight manual, so few types have one.",
    )

    if data.pending_days:
        st.warning("Not yet processed: " + ", ".join(data.pending_days) + ". Run `python build_day.py DATE`.")

filters = Filters(
    start=pd.Timestamp(start_day, tz="UTC"),
    end=pd.Timestamp(end_day, tz="UTC") + pd.Timedelta(days=1),
    manufacturers=manufacturers,
    typecodes=typecodes,
    reg_countries=reg_countries,
    takeoff_countries=takeoff_countries,
    landing_countries=landing_countries,
    aircraft=picked,
    callsign=callsign,
)
allowed = filters.aircraft_set(aircraft)
events, pairs, flights, icing = filters.apply_airport_countries(
    filters.apply(data.events, allowed), filters.apply(data.pairs, allowed),
    filters.apply(data.flights, allowed), filters.apply(data.icing, allowed),
)

confident = CONFIDENCE_ORDER[CONFIDENCE_ORDER.index(min_conf):]
wind = events[events["crosswind_kt"].notna() & events["runway_confidence"].isin(confident)]
takeoffs, landings = events[events["event"] == "takeoff"], events[events["event"] == "landing"]
wind_to, wind_ldg = wind[wind["event"] == "takeoff"], wind[wind["event"] == "landing"]
encounters = icing[icing["encounter"]] if len(icing) else icing

# ---------------------------------------------------------------- headline
st.title("✈️ Flight Ops Panel")
scope = [f"{start_day} → {end_day} (UTC)"]
for name, values in (("manufacturer", manufacturers), ("type", typecodes), ("reg. country", reg_countries),
                     ("takeoff country", takeoff_countries), ("landing country", landing_countries)):
    if values:
        scope.append(f"{name}: {', '.join(values)}")
if picked:
    scope.append(f"aircraft: {', '.join(labels.get(i, i) for i in picked)}")
if callsign:
    scope.append(f"callsign ~ {callsign}")
st.caption(" · ".join(scope))

strong_to = int((wind_to["crosswind_kt"] >= threshold).sum())
strong_ldg = int((wind_ldg["crosswind_kt"] >= threshold).sum())


def share(n: int, total: int) -> str:
    return f"{n}  ({n / total:.0%})" if total else f"{n}"


c = st.columns(4)
c[0].metric("Takeoffs", f"{len(takeoffs):,}")
c[1].metric("Landings", f"{len(landings):,}")
if len(pairs):
    few = f" (only {len(pairs)} flight{'s' if len(pairs) > 1 else ''})" if len(pairs) < 10 else ""
    c[2].metric(f"Avg flight duration{few}", fmt_duration(pairs["duration_min"].mean()),
                help=f"Takeoff → landing, from {len(pairs)} flight(s) where both were observed. "
                     "Few flights means a short or patchy collection window; treat the average with care.")
else:
    c[2].metric("Avg flight duration (tracked)", fmt_duration(flights["duration_min"].mean()),
                help="No flight had both takeoff and landing observed; this is first-to-last sighting "
                     "time, which is shorter than the real flight when coverage is partial.")
c[3].metric("Flights with icing encounters", f"{len(encounters):,}",
            help="Airborne flights that crossed an icing SIGMET/AIRMET area or passed near an icing pilot "
                 "report, whether or not their takeoff or landing was observed (icing happens en route, "
                 "so this can exceed takeoffs + landings). Model-only icing potential is not counted "
                 "(see the Icing tab).")

c = st.columns(4)
c[0].metric("Avg crosswind at takeoff", fmt_kt(wind_to["crosswind_kt"].mean()),
            help=f"Mean steady crosswind on the runway used, from {len(wind_to)} takeoff(s) with runway "
                 f"confidence ≥ {min_conf} and a METAR.")
c[1].metric("Avg crosswind at landing", fmt_kt(wind_ldg["crosswind_kt"].mean()),
            help=f"From {len(wind_ldg)} landing(s) with runway confidence ≥ {min_conf} and a METAR.")
c[2].metric(f"Takeoffs with ≥ {threshold} kt crosswind", share(strong_to, len(wind_to)),
            help="Count and share of the takeoffs with a rated crosswind.")
c[3].metric(f"Landings with ≥ {threshold} kt crosswind", share(strong_ldg, len(wind_ldg)),
            help="Count and share of the landings with a rated crosswind.")
st.caption(
    f"Max crosswind: takeoff {fmt_kt(wind_to['crosswind_kt'].max())}, landing {fmt_kt(wind_ldg['crosswind_kt'].max())}"
    f" · model-only icing potential: {len(icing) - len(encounters):,} flight(s)"
    f" · tracked flights: {len(flights):,} (avg {fmt_duration(flights['duration_min'].mean())} first-to-last sighting)"
)

if len(pairs):
    dur_kpi = (f"Avg flight duration{few}", fmt_duration(pairs["duration_min"].mean()),
               f"takeoff -> landing, {len(pairs)} flight(s)")
else:
    dur_kpi = ("Avg flight duration (tracked)", fmt_duration(flights["duration_min"].mean()), "first to last sighting")
REPORT = ReportContent(
    scope=" · ".join(scope),
    settings=f"runway confidence >= {min_conf}, strong crosswind >= {threshold} kt, charts grouped by {grain.lower()}.",
    note=(f"Crosswind averages use runway confidence >= {min_conf} and a METAR. Max crosswind: takeoff "
          f"{fmt_kt(wind_to['crosswind_kt'].max())}, landing {fmt_kt(wind_ldg['crosswind_kt'].max())}. Model-only icing "
          f"potential: {len(icing) - len(encounters):,} flight(s). Tracked flights: {len(flights):,} "
          f"(avg {fmt_duration(flights['duration_min'].mean())} first-to-last sighting)."),
    kpis=[
        ("Takeoffs", f"{len(takeoffs):,}", ""),
        ("Landings", f"{len(landings):,}", ""),
        dur_kpi,
        ("Flights with icing encounters", f"{len(encounters):,}", "airborne flights, takeoff/landing not needed"),
        ("Avg crosswind at takeoff", fmt_kt(wind_to["crosswind_kt"].mean()), f"{len(wind_to)} rated takeoff(s)"),
        ("Avg crosswind at landing", fmt_kt(wind_ldg["crosswind_kt"].mean()), f"{len(wind_ldg)} rated landing(s)"),
        (f"Takeoffs with >= {threshold} kt crosswind", share(strong_to, len(wind_to)), f"max {fmt_kt(wind_to['crosswind_kt'].max())}"),
        (f"Landings with >= {threshold} kt crosswind", share(strong_ldg, len(wind_ldg)), f"max {fmt_kt(wind_ldg['crosswind_kt'].max())}"),
    ],
)

tab_time, tab_wind, tab_ice, tab_flights, tab_break, tab_hist, tab_br, tab_gloss = st.tabs(
    ["Over time", "Crosswind", "Icing", "Flight duration", "Breakdown", "Icing history", "Brazil icing", "Glossary"]
)

# ---------------------------------------------------------------- over time
with tab_time:
    if events.empty and icing.empty:
        st.info("No takeoffs, landings or icing data for these filters.")
        REPORT.charts["counts"] = ChartItem("Takeoffs and landings", empty="No data for these filters.")
    else:
        ev = events.assign(period=bucket(events["time"], grain), Event=events["event"].map(EVENT_LABEL))
        periods = pd.Series(sorted(pd.concat([ev["period"], bucket(icing["time"], grain)]).unique()))
        counts = (
            ev.groupby(["period", "Event"]).size()
            .reindex(pd.MultiIndex.from_product([periods, ["Takeoff", "Landing"]], names=["period", "Event"]), fill_value=0)
            .rename("count").reset_index()
        )
        counts["Period"] = period_label(counts["period"], grain)
        st.subheader(f"Takeoffs and landings per {grain.lower()}")
        show_bars(
            alt.Chart(counts).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("Period:O", title=None, axis=alt.Axis(labelAngle=0), scale=period_axis(len(periods))),
                xOffset=alt.XOffset("Event:N", sort=["Takeoff", "Landing"]),
                y=alt.Y("count:Q", title="Events"),
                color=alt.Color("Event:N", scale=EVENT_SCALE, legend=alt.Legend(orient="top", title=None)),
                tooltip=["Period", "Event", alt.Tooltip("count:Q", title="Count")],
            ).properties(height=280),
            len(periods), key="counts", title=f"Takeoffs and landings per {grain.lower()}",
        )

        wv = wind.assign(period=bucket(wind["time"], grain), Event=wind["event"].map(EVENT_LABEL))
        avg = wv.groupby(["period", "Event"])["crosswind_kt"].agg(["mean", "max", "size"]).reset_index()
        avg["Period"] = period_label(avg["period"], grain)
        left, right = st.columns(2)
        with left:
            st.subheader("Average crosswind")
            if avg.empty:
                st.info("No events with a confident runway and a METAR.")
                REPORT.charts["wind"] = ChartItem("Average crosswind", empty="No events with a confident runway and a METAR.")
            else:
                base = alt.Chart(avg).encode(
                    x=alt.X("Period:O", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("mean:Q", title="Avg crosswind (kt)"),
                    color=alt.Color("Event:N", scale=EVENT_SCALE, legend=alt.Legend(orient="top", title=None)),
                    tooltip=["Period", "Event", alt.Tooltip("mean:Q", title="Avg kt", format=".1f"),
                             alt.Tooltip("max:Q", title="Max kt", format=".1f"), alt.Tooltip("size:Q", title="Events")],
                )
                wind_chart = (base.mark_line(strokeWidth=2) + base.mark_point(size=64, filled=True)).properties(height=240)
                REPORT.charts["wind"] = ChartItem("Average crosswind", wind_chart)
                st.altair_chart(wind_chart, width="stretch")
        with right:
            st.subheader("Icing encounters")
            ic = encounters.assign(period=bucket(encounters["time"], grain)) if len(encounters) else None
            if ic is None or ic.empty:
                st.info("No icing encounters for these filters.")
                REPORT.charts["ice"] = ChartItem("Icing encounters", empty="No icing encounters for these filters.")
            else:
                per = ic.groupby("period").size().rename("Flights").reset_index()
                per["Period"] = period_label(per["period"], grain)
                show_bars(
                    alt.Chart(per).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=ICING_COLOR).encode(
                        x=alt.X("Period:O", title=None, axis=alt.Axis(labelAngle=0), scale=period_axis(len(per))),
                        y=alt.Y("Flights:Q", title="Flights"),
                        tooltip=["Period", "Flights"],
                    ).properties(height=240),
                    len(per), 120, key="ice", title="Icing encounters",
                )
        with st.expander("Table view"):
            st.dataframe(counts.pivot_table(index="Period", columns="Event", values="count"), width="stretch")

# ---------------------------------------------------------------- crosswind
with tab_wind:
    if wind.empty:
        st.info("No takeoffs/landings with a confidently identified runway and a METAR for these filters.")
        REPORT.charts["dist"] = ChartItem("Crosswind distribution", empty="No rated takeoffs/landings for these filters.")
    else:
        dist = (
            wind.assign(Event=wind["event"].map(EVENT_LABEL))
            .groupby(["Event", "crosswind_category"]).size().rename("n").reset_index()
        )
        dist["share"] = dist["n"] / dist.groupby("Event")["n"].transform("sum")
        st.subheader("Crosswind distribution")
        show_bars(
            alt.Chart(dist).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("crosswind_category:N", sort=CATEGORY_ORDER, title=None, axis=alt.Axis(labelAngle=0),
                        scale=period_axis(dist["crosswind_category"].nunique())),
                xOffset=alt.XOffset("Event:N", sort=["Takeoff", "Landing"]),
                y=alt.Y("share:Q", title="Share of events", axis=alt.Axis(format="%")),
                color=alt.Color("Event:N", scale=EVENT_SCALE, legend=alt.Legend(orient="top", title=None)),
                tooltip=["Event", alt.Tooltip("crosswind_category:N", title="Crosswind"),
                         alt.Tooltip("n:Q", title="Events"), alt.Tooltip("share:Q", title="Share", format=".0%")],
            ).properties(height=260),
            dist["crosswind_category"].nunique(), 180, key="dist", title="Crosswind distribution",
        )

        st.subheader("By airport")
        by_airport = (
            wind.groupby(["airport_ident", "airport_name", "airport_country", "event"])["crosswind_kt"]
            .agg(["size", "mean", "max"]).unstack("event")
        )
        by_airport.columns = [f"{stat} {kind}" for stat, kind in by_airport.columns]
        by_airport = by_airport.rename(columns={
            "size takeoff": "Takeoffs", "size landing": "Landings",
            "mean takeoff": "Avg xwind TO (kt)", "mean landing": "Avg xwind LDG (kt)",
            "max takeoff": "Max xwind TO (kt)", "max landing": "Max xwind LDG (kt)",
        }).reset_index().rename(columns={"airport_ident": "Airport", "airport_name": "Name", "airport_country": "Country"})
        REPORT.tables["airports"] = TableItem("Crosswind by airport", by_airport.round(1))
        st.dataframe(by_airport.round(1), width="stretch", hide_index=True)

        st.subheader("Strongest crosswinds")
        top = with_aircraft(wind.sort_values("crosswind_kt", ascending=False).head(100), aircraft)
        strongest = (
            top.assign(Event=top["event"].map(EVENT_LABEL), Time=top["time"].dt.strftime("%Y-%m-%d %H:%M"))[[
                "Time", "Event", "callsign", "registration", "typecode", "airport_ident", "runway",
                "wdir", "wspd", "wgst", "crosswind_kt", "crosswind_from", "gust_crosswind_kt", "headwind_kt",
                "runway_confidence", "rawOb",
            ]].rename(columns={
                "callsign": "Callsign", "registration": "Reg.", "typecode": "Type", "airport_ident": "Airport",
                "runway": "Runway", "wdir": "Wind dir", "wspd": "Wind kt", "wgst": "Gust kt",
                "crosswind_kt": "Crosswind kt", "crosswind_from": "From", "gust_crosswind_kt": "Gust xwind kt",
                "headwind_kt": "Headwind kt", "runway_confidence": "Runway conf.", "rawOb": "METAR",
            })
        )
        REPORT.tables["strong"] = TableItem("Strongest crosswinds", strongest.drop(columns="METAR"))
        st.dataframe(strongest, width="stretch", hide_index=True)
        st.caption("Headwind below zero is a tailwind. Crosswind uses the METAR's 2/10-minute mean wind; "
                   "gust crosswind uses the reported gust.")

        st.subheader("Compared with the maximum demonstrated crosswind")
        rated = wind[wind["pct_of_ref"].notna()]
        if tcds_only:
            rated = rated[rated["ref_source_type"] == "TCDS"]
        if rated.empty:
            st.info("None of these events is by an aircraft type in the reference table "
                    "(crosswind_analysis/max_demonstrated_crosswind.csv)"
                    + (" with a TCDS-sourced value." if tcds_only else "."))
            REPORT.charts["ref"] = ChartItem("Crosswind as % of maximum demonstrated, by type",
                                             empty="No events by a type with a reference value.")
        else:
            c = st.columns(4)
            c[0].metric("Events with a reference", f"{len(rated):,}",
                        help=f"{len(rated) / len(wind):.0%} of rated events; the rest are types not in the table.")
            c[1].metric("Median % of reference", f"{rated['pct_of_ref'].median():.0f}%")
            c[2].metric("Highest % of reference", f"{rated['pct_of_ref'].max():.0f}%")
            c[3].metric("Events ≥ 50% of reference", f"{(rated['pct_of_ref'] >= 50).sum():,}")
            by_type = (
                rated.assign(Event=rated["event"].map(EVENT_LABEL))
                .groupby(["typecode", "ref_family", "Event"])["pct_of_ref"].agg(["mean", "max", "size"]).reset_index()
                .rename(columns={"typecode": "Type", "ref_family": "Family"})
            )
            order = by_type.groupby("Type")["max"].max().sort_values(ascending=False).index.tolist()
            ref_chart = alt.Chart(by_type).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
                y=alt.Y("Type:N", sort=order, title=None),
                yOffset=alt.YOffset("Event:N", sort=["Takeoff", "Landing"]),
                x=alt.X("mean:Q", title="Average crosswind, % of maximum demonstrated", scale=alt.Scale(domainMin=0)),
                color=alt.Color("Event:N", scale=EVENT_SCALE, legend=alt.Legend(orient="top", title=None)),
                tooltip=["Type", "Family", "Event", alt.Tooltip("mean:Q", title="Avg %", format=".0f"),
                         alt.Tooltip("max:Q", title="Max %", format=".0f"), alt.Tooltip("size:Q", title="Events")],
            ).properties(height=max(120, 34 * len(order)))
            REPORT.charts["ref"] = ChartItem("Average crosswind as % of maximum demonstrated, by type", ref_chart)
            st.altair_chart(ref_chart, width="stretch")
            top_ref = with_aircraft(rated.sort_values("pct_of_ref", ascending=False).head(100), aircraft)
            ref_table = top_ref.assign(
                Event=top_ref["event"].map(EVENT_LABEL), Time=top_ref["time"].dt.strftime("%Y-%m-%d %H:%M"),
            )[[
                "Time", "Event", "callsign", "registration", "typecode", "airport_ident", "runway", "wdir", "wspd",
                "wgst", "xw_vs_ref_kt", "ref_basis", "ref_kt", "ref_gust_kt", "pct_of_ref", "ref_kind", "ref_source_type",
                "ref_confidence",
            ]].rename(columns={
                "callsign": "Callsign", "registration": "Reg.", "typecode": "Type", "airport_ident": "Airport",
                "runway": "Runway", "wdir": "Wind dir", "wspd": "Wind kt", "wgst": "Gust kt",
                "xw_vs_ref_kt": "Crosswind used (kt)", "ref_basis": "Compared", "ref_kt": "Ref. steady (kt)",
                "ref_gust_kt": "Ref. gust (kt)", "pct_of_ref": "% of reference",
                "ref_kind": "Reference type", "ref_source_type": "Source",
                "ref_confidence": "Ref. confidence",
            })
            REPORT.tables["ref"] = TableItem("Highest crosswind relative to the type's maximum demonstrated", ref_table)
            st.dataframe(ref_table, width="stretch", hide_index=True)
            st.caption(
                "Reference values: maximum demonstrated crosswind, dry runway, from "
                "crosswind_analysis/max_demonstrated_crosswind.csv. **Source**: *TCDS* = read from a type "
                "certificate data sheet (only a few types publish it there; most TCDS refer to the AFM); "
                "*investigation report* = AFM/FCOM value quoted in an official accident/incident report; "
                "*secondary* = AFM/FCOM/POH value as quoted elsewhere; *assumed* = copied from a sibling variant. "
                "Steady crosswind is compared with the steady reference and gust crosswind with the gust reference "
                "(e.g. A320: 33 kt gusting 38 kt); the worse ratio counts. Not an operating limit."
            )

# ---------------------------------------------------------------- icing
with tab_ice:
    if icing.empty:
        st.info("No icing data for these filters. Icing needs raw snapshots and `build_day.py` within 15 days.")
    else:
        c = st.columns(4)
        c[0].metric("Encounters (reports/advisories)", f"{len(encounters):,}")
        c[1].metric("Near an icing pilot report", f"{(icing['n_icing_pireps_nearby'] > 0).sum():,}")
        c[2].metric("Likely filed the report", f"{icing['possible_pirep_reporter'].fillna(False).astype(bool).sum():,}")
        c[3].metric("Model potential only", f"{len(icing) - len(encounters):,}")
        show_model = st.toggle("Include model-only icing potential", value=False)
        REPORT.ice_title = "Icing (including model-only potential)" if show_model else "Icing encounters"
        REPORT.ice_line = (
            f"Encounters (reports/advisories): {len(encounters):,} | near an icing pilot report: "
            f"{(icing['n_icing_pireps_nearby'] > 0).sum():,} | likely filed the report: "
            f"{icing['possible_pirep_reporter'].fillna(False).astype(bool).sum():,} | model potential only: "
            f"{len(icing) - len(encounters):,}"
        )
        table = icing if show_model else encounters
        table = with_aircraft(table.sort_values(["max_severity_rank", "n_icing_pireps_nearby"], ascending=False), aircraft)
        ice_table = (
            table.assign(
                Severity=table["max_severity_rank"].map(SEVERITY),
                Time=table["time"].dt.strftime("%Y-%m-%d %H:%M"),
            )[[
                "Time", "callsign", "registration", "manufacturer", "typecode", "operator", "Severity", "sources",
                "n_advisory_areas", "n_icing_pireps_nearby", "possible_pirep_reporter", "model_minutes_in_icing",
                "min_alt_ft", "max_alt_ft",
            ]].rename(columns={
                "callsign": "Callsign", "registration": "Reg.", "manufacturer": "Manufacturer", "typecode": "Type",
                "operator": "Operator", "sources": "Evidence", "n_advisory_areas": "Icing areas crossed",
                "n_icing_pireps_nearby": "Icing PIREPs nearby", "possible_pirep_reporter": "Likely reporter",
                "model_minutes_in_icing": "Model icing (min)", "min_alt_ft": "Min alt (ft)", "max_alt_ft": "Max alt (ft)",
            })
        )
        REPORT.tables["ice"] = TableItem("Icing", ice_table, limit=40)
        st.dataframe(ice_table, width="stretch", hide_index=True)
        st.caption("ADS-B cannot show ice accretion: these flights flew through airspace where icing was "
                   "forecast or reported. Details per evidence item: data/icing/icing_exposures_DATE.csv.")

    st.subheader("Forecast vs observed icing")
    ver = data.verification
    ver = ver[(ver["time"] >= filters.start) & (ver["time"] < filters.end)] if len(ver) else ver
    if ver.empty:
        st.info("No verified days in this period. `build_day.py` (or `verify_icing.py DATE`) scores the icing "
                "advisories against pilot reports.")
        REPORT.tables["verif"] = TableItem("Forecast vs observed icing", pd.DataFrame())
    else:
        agg = ver.groupby("product", sort=False).agg(
            days=("date", "nunique"), **{c: (c, "sum") for c in COUNT_COLUMNS},
            area_pct=("area_pct", "mean"), volume_pct=("volume_pct", "mean"),
        ).reset_index()
        sc = verification_scores(agg)
        verif = pd.DataFrame({
            "Product": sc["product"], "Days": sc["days"],
            "Icing reports": sc["n_yes"], "PODy": sc["PODy"],
            "MOD+ reports": sc["n_mod"], "PODy MOD+": sc["PODy_mod"],
            "No-icing reports": sc["n_no"], "PODn": sc["PODn"], "TSS": sc["TSS"],
            "POFD (MOG)": sc["POFD_mog"], "PSS (MOG)": sc["PSS_mog"],
            "Area covered %": sc["area_pct"], "Airspace covered %": sc["volume_pct"],
        }).round(2)
        REPORT.tables["verif"] = TableItem("Forecast vs observed icing (pilot reports)", verif)
        st.dataframe(verif, width="stretch", hide_index=True)
        st.caption(
            "All pilot reports in the period; aircraft filters don't apply. **PODy**: share of icing reports "
            "(light or worse) inside a valid advisory at their level. **PODn**: share of no-icing reports outside "
            "every advisory. **TSS** = PODy + PODn − 1. **POFD / PSS (MOG)**: NOAA GSD-50 scoring for "
            "moderate-or-greater forecasts: a lighter or no-icing report inside counts as a false alarm; "
            "PSS = PODy MOD+ − POFD. **Covered %**: share of the contiguous-US area / airspace "
            "(surface–FL300) inside the product, time-averaged: a product covering everything would score PODy = 1, "
            "so read PODy together with coverage. Method after Brown et al. (1997), *Weather and Forecasting* 12, "
            "890–914. The model row applies the −20…0 °C and RH ≥ 85 % rule at each report's position and level."
        )

# ---------------------------------------------------------------- durations
with tab_flights:
    if pairs.empty:
        st.info("No flight had both its takeoff and landing observed for these filters. "
                f"Tracked flights (first to last sighting): {len(flights):,}, "
                f"average {fmt_duration(flights['duration_min'].mean())}.")
        REPORT.charts["dur"] = ChartItem("Flight duration (takeoff -> landing)",
                                         empty="No flight had both its takeoff and landing observed.")
        REPORT.dur_note = (f"Tracked flights (first to last sighting): {len(flights):,}, "
                           f"average {fmt_duration(flights['duration_min'].mean())}.")
    else:
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Flight duration (takeoff → landing)")
            dur_chart = (
                alt.Chart(pairs).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=EVENT_COLORS[0]).encode(
                    x=alt.X("duration_min:Q", bin=alt.Bin(maxbins=30), title="Minutes"),
                    y=alt.Y("count():Q", title="Flights"),
                    tooltip=[alt.Tooltip("duration_min:Q", bin=alt.Bin(maxbins=30), title="Minutes"),
                             alt.Tooltip("count():Q", title="Flights")],
                ).properties(height=260)
            )
            REPORT.charts["dur"] = ChartItem("Flight duration (takeoff -> landing)", dur_chart)
            st.altair_chart(dur_chart, width="stretch")
        with right:
            st.subheader("Routes")
            routes = (
                pairs.groupby(["from_airport", "to_airport"])["duration_min"].agg(["size", "mean"])
                .reset_index().sort_values("size", ascending=False)
                .rename(columns={"from_airport": "From", "to_airport": "To", "size": "Flights", "mean": "Avg min"})
            )
            REPORT.tables["routes"] = TableItem("Routes (takeoff -> landing)", routes.round(1))
            st.dataframe(routes.round(1), width="stretch", hide_index=True, height=260)
        REPORT.dur_note = (f"{len(pairs)} flight(s) with both takeoff and landing observed. Tracked flights "
                           f"(first to last sighting, includes partial coverage): {len(flights):,}, "
                           f"average {fmt_duration(flights['duration_min'].mean())}.")
        st.caption(REPORT.dur_note)

# ---------------------------------------------------------------- breakdown
with tab_break:
    dims = {"Manufacturer": "manufacturer", "Aircraft type": "typecode", "Registration country": "origin_country",
            "Operator": "operator", "Aircraft": "label", "Airport (takeoffs/landings only)": "airport_ident"}
    dim_name = st.selectbox("Break down by", list(dims))
    dim = dims[dim_name]
    a = aircraft[["icao24", "manufacturer", "typecode", "operator", "label"]]

    def keyed(df: pd.DataFrame) -> pd.DataFrame:
        out = df.drop(columns=[c for c in ("manufacturer", "typecode", "operator", "label") if c in df]).merge(a, on="icao24", how="left")
        if dim == "origin_country" and "origin_country" not in out:
            out = out.merge(aircraft[["icao24", "origin_country"]], on="icao24", how="left")
        if dim in out:
            out[dim] = out[dim].fillna(UNKNOWN)
        return out

    ev_k, wind_k = keyed(events), keyed(wind)
    parts = [
        ev_k.groupby([dim, "event"]).size().unstack("event").reindex(columns=["takeoff", "landing"])
        .rename(columns={"takeoff": "Takeoffs", "landing": "Landings"}),
        wind_k.groupby([dim, "event"])["crosswind_kt"].mean().unstack("event").reindex(columns=["takeoff", "landing"])
        .rename(columns={"takeoff": "Avg xwind TO (kt)", "landing": "Avg xwind LDG (kt)"}),
        wind_k[wind_k["crosswind_kt"] >= threshold].groupby(dim).size().rename(f"Events ≥ {threshold} kt"),
    ]
    if dim != "airport_ident":
        if len(encounters):
            parts.append(keyed(encounters).groupby(dim).size().rename("Icing encounters"))
        if len(pairs):
            pk = keyed(pairs).groupby(dim)["duration_min"]
            parts += [pk.size().rename("Flights (TO→LDG)"), pk.mean().rename("Avg duration (min)")]
    table = pd.concat(parts, axis=1)
    table = table.fillna({c: 0 for c in table.columns if not c.startswith(("Avg",))})
    table = table.sort_values("Takeoffs", ascending=False) if "Takeoffs" in table else table
    breakdown = table.round(1).reset_index().rename(columns={dim: dim_name})
    REPORT.breakdown_title = f"Breakdown by {dim_name.replace(' (takeoffs/landings only)', '')}"
    REPORT.tables["break"] = TableItem(REPORT.breakdown_title, breakdown, limit=30)
    st.dataframe(breakdown, width="stretch", hide_index=True)
    if dim == "airport_ident":
        st.caption("Icing and duration are per flight, not per airport, so they're left out here.")

# ---------------------------------------------------------------- icing history (G-AIRMET vs PIREPs, years)
@st.cache_data(show_spinner="Loading icing history…")
def get_history(signature: tuple):
    return load_history()


with tab_hist:
    hist_files = [HISTORY_DIR / "gairmet_verification.parquet", HISTORY_DIR / "pirep_icing_climatology_monthly.csv"]
    hv, hc = get_history(tuple((str(f), f.stat().st_mtime) for f in hist_files if f.exists()))
    if hv.empty:
        st.info("No icing history yet. Build it with `python icing_history.py backfill`, then `verify` and `report`.")
        REPORT.charts["hist_year"] = ChartItem("G-AIRMET skill by year", empty="No icing history built yet.")
    else:
        st.caption(
            f"G-AIRMET icing forecasts scored against pilot reports, {hv['cycle'].min():%b %Y} – {hv['cycle'].max():%b %Y}, "
            "using the method of NOAA Technical Memorandum OAR GSD-50 (regular issuances, reports within ±30 min, "
            "moderate-or-greater = light-moderate or worse). Independent of the filters on the left."
        )
        c1, c2 = st.columns(2)
        lead = c1.segmented_control("Forecast lead (h)", [0, 3, 6, 9, 12], default=0, key="hist_lead") or 0
        season = c2.segmented_control("Season", ["All year", "Jan–Mar (GSD-50 season)"], default="All year",
                                      key="hist_season") or "All year"
        sel = hv[hv["lead_h"] == lead]
        if season != "All year":
            sel = sel[sel["jfm"]]
        yearly = summarize(sel, ["year"])
        long = yearly.melt(id_vars=["year"], value_vars=["POD", "POFD", "PSS"], var_name="Score", value_name="value")
        score_scale = alt.Scale(domain=["POD", "POFD", "PSS"], range=SCORE_COLORS)
        base = alt.Chart(long).encode(
            x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("value:Q", title="Score", scale=alt.Scale(domain=[-0.1, 1])),
            color=alt.Color("Score:N", scale=score_scale, legend=alt.Legend(orient="top", title=None)),
            tooltip=["year", "Score", alt.Tooltip("value:Q", format=".2f")],
        )
        layers = [base.mark_line(strokeWidth=2), base.mark_point(size=64, filled=True)]
        ref = GSD50_REFERENCE.get(lead, {})
        if ref:
            rules = pd.DataFrame([{"Score": k, "value": val, "label": f"GSD-50 {k} {val:.2f}"} for k, val in ref.items()])
            layers.append(alt.Chart(rules).mark_rule(strokeDash=[4, 4], strokeWidth=1.5).encode(
                y="value:Q", color=alt.Color("Score:N", scale=score_scale, legend=None),
                tooltip=["label"]))
        year_chart = alt.layer(*layers).properties(height=280)
        st.subheader(f"G-AIRMET skill by year, {lead} h lead" + ("" if season == "All year" else ", January–March"))
        st.altair_chart(year_chart, width="stretch")
        st.caption("Dashed lines: GSD-50's G-AIRMET result for Jan–Mar 2013 (POD ≈ 0.60 at 0 h and ≈ 0.50 at 12 h, "
                   "POFD ≈ 0.40). POD = share of moderate-or-greater reports inside; POFD = share of lighter or "
                   "no-icing reports inside; PSS = POD − POFD.")
        REPORT.charts["hist_year"] = ChartItem(f"G-AIRMET skill by year ({lead} h lead, {season.lower()})", year_chart)

        left, right = st.columns(2)
        with left:
            st.subheader("Skill by forecast lead")
            sel_all = hv if season == "All year" else hv[hv["jfm"]]
            by_lead = summarize(sel_all, ["lead_h"]).melt(id_vars=["lead_h"], value_vars=["POD", "POFD", "PSS"],
                                                           var_name="Score", value_name="value")
            lb = alt.Chart(by_lead).encode(
                x=alt.X("lead_h:O", title="Lead (h)", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("value:Q", title="Score", scale=alt.Scale(domain=[-0.1, 1])),
                color=alt.Color("Score:N", scale=score_scale, legend=alt.Legend(orient="top", title=None)),
                tooltip=["lead_h", "Score", alt.Tooltip("value:Q", format=".2f")],
            )
            lead_chart = (lb.mark_line(strokeWidth=2) + lb.mark_point(size=64, filled=True)).properties(height=240)
            st.altair_chart(lead_chart, width="stretch")
            REPORT.charts["hist_lead"] = ChartItem("G-AIRMET skill by forecast lead", lead_chart)
        with right:
            st.subheader("Icing pilot reports per month")
            if hc.empty:
                st.info("Run `python icing_history.py report` to build the pilot-report record.")
            else:
                clim = hc.assign(date=pd.to_datetime(hc["month"]), lighter=hc["reports"] - hc["mog"] - hc["no_icing"])
                cl = clim.melt(id_vars=["date"], value_vars=["mog", "lighter", "no_icing"], var_name="Reports", value_name="n")
                cl["Reports"] = cl["Reports"].map({"mog": "Moderate or worse", "lighter": "Trace/light", "no_icing": "No icing"})
                clim_chart = alt.Chart(cl).mark_line(strokeWidth=2).encode(
                    x=alt.X("date:T", title=None), y=alt.Y("n:Q", title="Reports (contiguous US)"),
                    color=alt.Color("Reports:N", scale=alt.Scale(domain=["Moderate or worse", "Trace/light", "No icing"],
                                                                 range=SCORE_COLORS), legend=alt.Legend(orient="top", title=None)),
                    tooltip=[alt.Tooltip("date:T", format="%b %Y"), "Reports", "n"],
                ).properties(height=240)
                st.altair_chart(clim_chart, width="stretch")
                REPORT.charts["hist_clim"] = ChartItem("Icing pilot reports per month (contiguous US)", clim_chart)

        st.subheader("By year")
        tbl = yearly[["year", "forecasts", "hits", "misses", "false_alarms", "correct_no", "POD", "POFD", "PSS",
                      "volume_pct"]].round({"POD": 3, "POFD": 3, "PSS": 3, "volume_pct": 1})
        gsd = {"year": "GSD-50 (Jan–Mar 2013)", "forecasts": None, "hits": None, "misses": None, "false_alarms": None,
               "correct_no": None, "POD": ref.get("POD"), "POFD": ref.get("POFD"), "PSS": None, "volume_pct": None}
        hist_table = pd.concat([tbl.astype({"year": str}), pd.DataFrame([gsd])], ignore_index=True).rename(columns={
            "year": "Year", "forecasts": "Forecasts", "hits": "Hits", "misses": "Misses", "false_alarms": "False alarms",
            "correct_no": "Correct no", "volume_pct": "Airspace covered %"})
        st.dataframe(hist_table, width="stretch", hide_index=True)
        REPORT.tables["hist"] = TableItem(f"G-AIRMET verification by year ({lead} h lead, {season.lower()})", hist_table, limit=20)

# ---------------------------------------------------------------- Brazil: SIGMETs vs GFS (icing_brazil.py)
@st.cache_data(show_spinner="Loading the Brazil comparison…")
def get_brazil(signature: tuple):
    return {k: brazil.load_comparisons(k) for k in ("firs", "sigmets", "reports")}


with tab_br:
    br_files = sorted(brazil.BR_DIR.glob("compare_*.csv")) if brazil.BR_DIR.exists() else []
    br = get_brazil(tuple((f.name, f.stat().st_mtime) for f in br_files))
    firs = br["firs"]
    if firs.empty:
        st.info("No Brazil comparison yet. Build it with `python icing_brazil.py update --last-days 30`.")
    else:
        st.caption(
            f"Brazilian icing SIGMETs compared with the global GFS model, {firs['day'].min()} – {firs['day'].max()} "
            f"({firs['day'].nunique()} day(s)), every 3 h. Independent of the filters on the left. "
            + ("SIGMETs from REDEMET (DECEA). " if brazil.redemet_key() else
               "SIGMETs from NOAA's relay of DECEA's messages (30 days kept; set REDEMET_API_KEY for the full history). ")
            + "In the tropics most icing sits in convective cloud, warned for by thunderstorm SIGMETs, not icing SIGMETs."
        )
        fir_choice = st.segmented_control("FIR", ["Brazil", *brazil.BR_FIRS], default="Brazil", key="br_fir") or "Brazil"
        sel = firs[firs["fir"] == fir_choice]
        daily = sel.groupby("day")[brazil.AREA_COLUMNS].mean()
        lines = pd.DataFrame({
            "Model icing potential": 100 * daily["model_potential_km2"] / daily["fir_area_km2"],
            "Model supercooled liquid": 100 * daily["model_slw_km2"] / daily["fir_area_km2"],
            "Under an icing SIGMET": 100 * daily["sigmet_km2"] / daily["fir_area_km2"],
        }).reset_index().melt(id_vars="day", var_name="What", value_name="pct")
        lines["day"] = pd.to_datetime(lines["day"])
        base = alt.Chart(lines).encode(
            x=alt.X("day:T", title=None), y=alt.Y("pct:Q", title="% of the FIR area"),
            color=alt.Color("What:N", scale=alt.Scale(domain=["Model icing potential", "Model supercooled liquid",
                                                              "Under an icing SIGMET"], range=SCORE_COLORS),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("day:T", format="%d %b %Y"), "What", alt.Tooltip("pct:Q", format=".1f")],
        )
        br_chart = (base.mark_line(strokeWidth=2) + base.mark_point(size=48, filled=True)).properties(height=260)
        st.subheader(f"Share of {'the Brazilian FIRs' if fir_choice == 'Brazil' else fir_choice} with icing, per day")
        st.altair_chart(br_chart, width="stretch")
        REPORT.charts["br_daily"] = ChartItem(f"Share of {fir_choice} with icing, per day", br_chart)
        REPORT.br_note = (f"Brazilian icing SIGMETs vs GFS, {firs['day'].min()} - {firs['day'].max()}; FIR shown: {fir_choice}.")

        st.subheader("By FIR")
        fs = brazil.fir_summary(firs).rename(columns={
            "fir": "FIR", "snapshots": "Snapshots", "with_sigmet": "With SIGMET",
            "model_potential_pct_of_fir": "Model potential %", "model_slw_pct_of_fir": "Model supercooled liquid %",
            "model_slw_high_pct_of_fir": "Model >= 0.1 g/kg %", "sigmet_pct_of_fir": "Under SIGMET %",
            "sigmet_area_with_model_potential_pct": "SIGMET area with model potential %",
            "sigmet_area_with_model_slw_pct": "SIGMET area with model supercooled liquid %",
            "model_slw_high_under_sigmet_pct": "Model >= 0.1 g/kg under a SIGMET %"})
        st.dataframe(fs, width="stretch", hide_index=True)
        st.caption("Areas are time averages over the 3-hourly snapshots. SIGMET shares are measured at the SIGMET's own "
                   "levels. The model is not the truth: agreement means forecaster and model see the same thing.")
        REPORT.tables["br_fir"] = TableItem("By FIR", fs, limit=10)

        sig = br["sigmets"]
        if len(sig):
            if fir_choice != "Brazil":
                sig = sig[sig["fir"] == fir_choice]
            sig_t = sig.groupby(["day", "fir", "series", "valid"], sort=False).agg(
                severity=("severity", "first"), base_ft=("base_ft", "first"), top_ft=("top_ft", "first"),
                area_km2=("area_km2", "mean"), pct_potential=("pct_potential", "mean"), pct_slw=("pct_slw", "mean"),
                pct_area_slw_any_level=("pct_area_slw_any_level", "mean"), text=("text", "first"),
            ).reset_index().round(1).sort_values("valid", ascending=False).rename(columns={
                "valid": "Valid", "fir": "FIR", "series": "No.", "severity": "Severity", "base_ft": "Base (ft)",
                "top_ft": "Top (ft)", "area_km2": "Area (km²)", "pct_potential": "Volume with model potential %",
                "pct_slw": "Volume with model supercooled liquid %",
                "pct_area_slw_any_level": "Area with supercooled liquid at any of its levels %", "text": "Message"})
            st.subheader("Icing SIGMETs")
            st.dataframe(sig_t.drop(columns="day"), width="stretch", hide_index=True)
            REPORT.tables["br_sig"] = TableItem("Icing SIGMETs", sig_t.drop(columns=["day", "Message"]), limit=40)

        for case_file in sorted(brazil.BR_DIR.glob("case_*.json")):
            case = json.loads(case_file.read_text())
            st.subheader(f"Case: {case['label']}, {case['time_utc'][:16].replace('T', ' ')} UTC")
            st.caption(f"GFS profile at {case['lat']}, {case['lon']}"
                       + (f" (FL{case['fl']:03d} of interest)" if case.get("fl") else "")
                       + (f"; {len(case['sigmets'])} icing SIGMET(s) valid there." if case.get("sigmet_source")
                          else "; Brazilian SIGMETs for that date need a REDEMET API key."))
            for s_ in case.get("sigmets", []):
                st.code(s_["text"], language=None)
            st.dataframe(pd.DataFrame(case["profile"]).iloc[::-1], width="stretch", hide_index=True)

        if len(br["reports"]):
            st.subheader("Pilot reports with an icing group over Brazil")
            st.dataframe(br["reports"].drop(columns=["raw"], errors="ignore"), width="stretch", hide_index=True)

# ---------------------------------------------------------------- glossary
with tab_gloss:
    st.caption("Acronyms and terms used in this panel and the PDF report.")
    gloss = pd.DataFrame(glossary_rows())
    for group, rows in gloss.groupby("group", sort=False):
        st.subheader(group)
        st.table(rows[["term", "expansion", "meaning"]].rename(
            columns={"term": "Term", "expansion": "Stands for", "meaning": "Meaning"}).set_index("Term"))

# ---------------------------------------------------------------- PDF export
with pdf_slot:
    with st.popover("Export PDF report", icon=":material/picture_as_pdf:", width="stretch"):
        st.markdown("**Sections to include**")
        st.caption("Uses the filters currently applied. Title, filters and data sources are always included.")
        chosen = [key for key, (label, hint) in SECTIONS.items()
                  if st.checkbox(f"**{label}** · {hint}", value=True, key=f"pdf_section_{key}")]
        report, picked_sections = REPORT, list(chosen)
        st.download_button(
            "Download PDF", type="primary", icon=":material/download:", width="stretch",
            data=lambda: build_pdf(report, picked_sections),
            file_name=f"flight-ops-report_{start_day}_{end_day}.pdf", mime="application/pdf",
            disabled=not chosen, on_click="ignore",
        )
        if not chosen:
            st.caption("Pick at least one section.")
