"""PDF report for the Streamlit panel: the same sections, charts and tables
as the page, for the filters currently applied. Charts are the panel's own
Altair charts rendered to PNG by vl-convert; the PDF is laid out with fpdf2.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import struct
from dataclasses import dataclass, field
from typing import Optional

import altair as alt
import pandas as pd
import vl_convert as vlc
from fpdf import FPDF, FontFace
from fpdf.enums import TableCellFillMode

# id -> (label, what it contains); the order is the report order.
SECTIONS = {
    "summary": ("Summary", "headline metrics"),
    "time": ("Over time", "takeoffs/landings, average crosswind and icing per period"),
    "wind": ("Crosswind", "distribution, by airport, strongest crosswinds"),
    "ice": ("Icing", "flights with icing encounters"),
    "dur": ("Flight duration", "histogram and routes"),
    "break": ("Breakdown", "table by the dimension chosen in the Breakdown tab"),
    "history": ("Icing history", "G-AIRMET skill by year vs NOAA GSD-50, pilot-report record"),
    "brazil": ("Brazil icing", "Brazilian icing SIGMETs vs the GFS model, by FIR"),
    "glossary": ("Glossary", "acronyms and terms: POD, POFD, PSS, SIGMET, TCDS..."),
}
DARK_TO_LIGHT = {"#3987e5": "#2a78d6", "#d95926": "#eb6834", "#9085e9": "#6250d6", "#199e70": "#1baf7a"}
PRINT_CONFIG = {
    "background": "#ffffff", "view": {"stroke": None}, "font": "Helvetica, Arial, sans-serif",
    "axis": {"labelColor": "#52514e", "titleColor": "#52514e", "gridColor": "#e6e5e0", "domainColor": "#c9c8c1",
             "tickColor": "#c9c8c1", "labelFontSize": 11, "titleFontSize": 11, "titleFontWeight": 500},
    "legend": {"labelColor": "#0b0b0b", "orient": "top", "title": None, "labelFontSize": 11, "symbolType": "square"},
}
SOURCES = (
    "Data: OpenSky Network ADS-B state vectors and aircraft database; NOAA Aviation Weather Center METARs, SIGMETs, "
    "G-AIRMETs and PIREPs; NOAA GFS and Open-Meteo model data; DECEA SIGMETs; VAT-Spy FIR boundaries (CC BY-SA 4.0); "
    "OurAirports. Takeoffs, landings and runways are estimated from "
    "sampled positions; icing means the flight crossed airspace with forecast or reported icing, not that ice "
    "accreted. Not for operational use."
)
PX_PER_MM = 3.4
TEXT, MUTED, ACCENT = (11, 11, 11), (82, 81, 78), (42, 120, 214)


@dataclass
class ChartItem:
    title: str
    chart: Optional[alt.TopLevelMixin] = None
    empty: str = ""
    n_groups: Optional[int] = None
    px_per_group: int = 180


@dataclass
class TableItem:
    title: str
    df: pd.DataFrame
    limit: int = 25
    widths: Optional[list[float]] = None  # relative column widths; default: sized by the data


@dataclass
class ReportContent:
    scope: str = ""
    settings: str = ""
    note: str = ""
    kpis: list[tuple[str, str, str]] = field(default_factory=list)
    charts: dict[str, ChartItem] = field(default_factory=dict)
    tables: dict[str, TableItem] = field(default_factory=dict)
    ice_line: str = ""
    ice_title: str = "Icing encounters"
    dur_note: str = ""
    breakdown_title: str = "Breakdown"
    br_note: str = ""


def pdf_text(value) -> str:
    """The core PDF fonts only cover Latin-1."""
    s = str(value if value is not None else "")
    for a, b in (("→", "->"), ("≥", ">="), ("≤", "<="), ("≈", "~"), ("–", "-"), ("—", "-"), ("−", "-"), ("×", "x"),
                 ("·", "|"), ("⚠", ""), ("“", '"'), ("”", '"'), ("’", "'")):
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)) or v is pd.NA:
        return ""
    if isinstance(v, bool):
        return "yes" if v else ""
    if isinstance(v, float):
        return f"{v:.1f}".removesuffix(".0")
    return pdf_text(v)


class _PDF(FPDF):
    footer_text = ""

    def footer(self):
        self.set_y(-10)
        self.set_font("helvetica", size=7.5)
        self.set_text_color(*MUTED)
        self.cell(0, 5, pdf_text(self.footer_text), align="L")
        self.set_x(self.l_margin)
        self.cell(0, 5, f"Page {self.page_no()} of {{nb}}", align="R")


def _chart_png(item: ChartItem, width_mm: float) -> tuple[bytes, float, float]:
    avail = round(width_mm * PX_PER_MM)
    per = round(item.px_per_group * 0.8)
    width = max(item.n_groups * per, 220) if item.n_groups and item.n_groups * per < avail else avail
    spec = item.chart.properties(width=width).to_dict()
    text = json.dumps(spec)
    for dark, light in DARK_TO_LIGHT.items():
        text = text.replace(dark, light)
    spec = json.loads(text)
    spec["config"] = {**spec.get("config", {}), **PRINT_CONFIG}
    spec["autosize"] = {"type": "fit", "contains": "padding"}
    png = vlc.vegalite_to_png(spec, scale=2)
    w_px, h_px = struct.unpack(">II", png[16:24])  # PNG IHDR
    return png, w_px / 2 / PX_PER_MM, h_px / 2 / PX_PER_MM


def build_pdf(content: ReportContent, sections: list[str], source: str = "") -> bytes:
    want = set(sections)
    pdf = _PDF(orientation="L", unit="mm", format="A4")
    pdf.set_margins(12, 12, 12)
    pdf.set_auto_page_break(True, margin=14)
    pdf.footer_text = f"Flight Ops Report | {content.scope.split(' · ')[0]}"
    pdf.add_page()
    M, CW = 12.0, pdf.w - 24
    bottom = pdf.h - 14

    def need(h: float) -> None:
        if pdf.get_y() + h > bottom:
            pdf.add_page()

    def para(text: str, size: float = 8.5) -> None:
        pdf.set_font("helvetica", size=size)
        pdf.set_text_color(*MUTED)
        pdf.set_x(M)
        pdf.multi_cell(CW, size * 0.45, pdf_text(text))
        pdf.ln(1.5)

    def heading(text: str) -> None:
        need(30)
        pdf.set_font("helvetica", "B", 12)
        pdf.set_text_color(*TEXT)
        pdf.set_x(M)
        pdf.cell(CW, 7, pdf_text(text), new_x="LMARGIN", new_y="NEXT")

    def section(text: str, follow: float = 40) -> None:
        need(14 + follow)  # keep the heading with the start of its content
        y = pdf.get_y() + 2
        pdf.set_draw_color(*ACCENT)
        pdf.set_line_width(0.6)
        pdf.line(M, y, M + CW, y)
        pdf.set_line_width(0.2)
        pdf.set_y(y + 2)
        pdf.set_font("helvetica", "B", 14)
        pdf.set_text_color(*TEXT)
        pdf.cell(CW, 8, pdf_text(text), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    def prep_row(keys: list[str], width_mm: float):
        """Render a row of charts; returns (rendered, width, height in mm)."""
        items = [content.charts[k] for k in keys if k in content.charts]
        rendered = [(it, _chart_png(it, width_mm) if it.chart is not None else None) for it in items]
        row_h = max((r[2] if r else 8) for _, r in rendered) + 8 if rendered else 0
        return rendered, width_mm, row_h

    def chart_row(prepped) -> None:
        rendered, width_mm, row_h = prepped
        if not rendered:
            return
        need(row_h)
        y = pdf.get_y()
        for i, (it, r) in enumerate(rendered):
            x = M + i * (width_mm + 6)
            pdf.set_xy(x, y)
            pdf.set_font("helvetica", "B", 10.5)
            pdf.set_text_color(*TEXT)
            pdf.cell(width_mm, 5, pdf_text(it.title))
            if r:
                png, w_mm, h_mm = r
                pdf.image(io.BytesIO(png), x=x, y=y + 6, w=w_mm, h=h_mm)
            else:
                pdf.set_xy(x, y + 7)
                pdf.set_font("helvetica", size=8.5)
                pdf.set_text_color(*MUTED)
                pdf.cell(width_mm, 5, pdf_text(it.empty))
        pdf.set_y(y + row_h + 3)

    def table(key: str, title: Optional[str] = None) -> None:
        item = content.tables.get(key)
        if title is None:  # "" means: no heading (the section heading is enough)
            title = item.title if item else ""
        if title:
            heading(title)
        if item is None or item.df.empty:
            para("Nothing for these filters.")
            return
        df = item.df.head(item.limit)
        numeric = [pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) for c in df.columns]
        # Size columns by their data; long headers wrap instead of stealing width.
        lengths = [max([min(len(str(c)), 9)] + [len(_fmt(v)) for v in df[c]]) for c in df.columns]
        widths = item.widths or [min(max(n, 6), 26) + 3 for n in lengths]
        need(20)
        pdf.set_font("helvetica", size=7.5)
        pdf.set_text_color(*TEXT)
        pdf.set_draw_color(221, 220, 214)
        with pdf.table(
            width=CW, col_widths=widths, line_height=4, padding=(0.8, 1.2),
            text_align=tuple("RIGHT" if n else "LEFT" for n in numeric),
            headings_style=FontFace(emphasis="BOLD", color=255, fill_color=ACCENT),
            cell_fill_color=(247, 247, 245), cell_fill_mode=TableCellFillMode.ROWS,
            borders_layout="HORIZONTAL_LINES", repeat_headings=1,
        ) as t:
            head = t.row()
            for c in df.columns:
                head.cell(pdf_text(c))
            for rec in df.itertuples(index=False):
                row = t.row()
                for v in rec:
                    row.cell(_fmt(v))
        if len(item.df) > item.limit:
            para(f"Top {item.limit} of {len(item.df)} rows.", 7.5)
        pdf.ln(3)

    # title block (always)
    pdf.set_font("helvetica", "B", 20)
    pdf.set_text_color(*TEXT)
    pdf.cell(CW, 10, "Flight Ops Report", new_x="LMARGIN", new_y="NEXT")
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    para(f"Generated {now} UTC" + (f" from {source}" if source else ""))
    para(f"Filters: {content.scope}", 9.5)
    para(f"Settings: {content.settings}")
    para("Sections: " + ", ".join(SECTIONS[s][0] for s in SECTIONS if s in want) + ".")

    half = (CW - 6) / 2
    if "summary" in want:
        section("Summary")
        gap, bh = 4, 19
        bw = (CW - 3 * gap) / 4
        for i, (label, value, sub) in enumerate(content.kpis):
            if i % 4 == 0:
                if i:
                    pdf.set_y(pdf.get_y() + bh + gap)
                need(bh)
            x, y = M + (i % 4) * (bw + gap), pdf.get_y()
            pdf.set_fill_color(244, 244, 242)
            pdf.set_draw_color(221, 220, 214)
            pdf.rect(x, y, bw, bh, style="DF", round_corners=True, corner_radius=2)
            for dy, size, style, color, text in ((2, 8, "", MUTED, label), (7, 14, "B", TEXT, value), (13.5, 7, "", MUTED, sub)):
                pdf.set_xy(x + 2.5, y + dy)
                pdf.set_font("helvetica", style, size)
                pdf.set_text_color(*color)
                pdf.cell(bw - 5, size * 0.45, pdf_text(text))
            pdf.set_y(y)
        pdf.set_y(pdf.get_y() + bh + 4)
        para(content.note)
    if "time" in want:
        first = prep_row(["counts"], CW)
        section("Over time", follow=first[2])
        chart_row(first)
        chart_row(prep_row(["wind", "ice"], half))
    if "wind" in want:
        first = prep_row(["dist"], half)
        section("Crosswind", follow=first[2])
        chart_row(first)
        table("airports")
        table("strong")
        para("Headwind below zero is a tailwind. Crosswind uses the METAR's mean wind; gust crosswind uses the reported gust.", 7.5)
        chart_row(prep_row(["ref"], CW))
        table("ref")
        para("Reference values: maximum demonstrated crosswind, dry runway. Source TCDS = read from a type certificate data "
             "sheet; investigation report = AFM/FCOM value quoted in an official accident report; secondary = value as quoted "
             "elsewhere; assumed = copied from a sibling variant. Steady crosswind is compared with the steady reference and "
             "gust crosswind with the gust reference; the worse ratio counts. Not an operating limit.", 7.5)
    if "ice" in want:
        section(content.ice_title)
        if content.ice_line:
            para(content.ice_line)
        table("ice", title="")
        table("verif")
        para("Forecast vs observed: all pilot reports in the period (aircraft filters don't apply). PODy = share of icing "
             "reports inside a valid advisory at their level; PODn = share of no-icing reports outside; TSS = PODy + PODn - 1; "
             "POFD/PSS (MOG) = NOAA GSD-50 scoring (lighter or no-icing report inside = false alarm; PSS = PODy MOD+ - POFD); "
             "covered % = share of the contiguous-US area/airspace inside the product. Method after Brown et al. (1997), "
             "Weather and Forecasting 12, 890-914.", 7.5)
    if "dur" in want:
        first = prep_row(["dur"], half)
        section("Flight duration", follow=first[2])
        chart_row(first)
        table("routes")
        if content.dur_note:
            para(content.dur_note)
    if "history" in want:
        first = prep_row(["hist_year"], CW)
        section("Icing history: G-AIRMET vs pilot reports", follow=first[2])
        chart_row(first)
        chart_row(prep_row(["hist_lead", "hist_clim"], half))
        table("hist")
        para("Method after NOAA Technical Memorandum OAR GSD-50 (Wandishin & Etherton 2013): regular G-AIRMET issuances, "
             "PIREPs within +/-30 min of the valid time, moderate-or-greater = light-moderate or worse; hit = MOG report "
             "inside, false alarm = lighter or no-icing report inside. G-AIRMET archive (IEM) starts March 2021.", 7.5)
    if "brazil" in want and "br_daily" in content.charts:
        first = prep_row(["br_daily"], CW)
        section("Brazil icing: SIGMETs vs the GFS model", follow=first[2])
        if content.br_note:
            para(content.br_note)
        chart_row(first)
        table("br_fir")
        table("br_sig")
        para("Model icing potential: -20 to 0 C and RH >= 85 % (GFS 0.25 deg, 1000-300 hPa, every 3 h); supercooled "
             "liquid: the same with model cloud liquid water. SIGMET shares are measured at the SIGMET's own levels. The "
             "model is not the truth: agreement means forecaster and model see the same thing.", 7.5)
    if "break" in want:
        section(content.breakdown_title)
        table("break", title="")
    if "glossary" in want:
        from .glossary import as_rows
        gl = pd.DataFrame(as_rows()).rename(columns={"group": "Group", "term": "Term", "expansion": "Stands for",
                                                     "meaning": "Meaning"})
        content.tables["glossary"] = TableItem("Glossary", gl, limit=len(gl), widths=[16, 20, 30, 90])
        section("Glossary", follow=30)
        table("glossary", title="")
    pdf.ln(2)
    para(SOURCES, 7.5)
    return bytes(pdf.output())
