"""Acronyms and terms used in the panel, the public site and the PDF report.
Single source: dashboard.py renders it, export_site.py writes it to
docs/data/glossary.json for the site."""
from __future__ import annotations

# (group, term, expansion, meaning)
GLOSSARY: list[tuple[str, str, str, str]] = [
    # ------------------------------------------------------------ forecast verification
    ("Forecast verification", "POD", "Probability of Detection",
     "Share of observed events the forecast caught. In the icing history: moderate-or-greater (MOG) pilot reports "
     "inside a valid G-AIRMET at their altitude, divided by all MOG reports. 1 is best."),
    ("Forecast verification", "POFD", "Probability of False Detection",
     "Share of non-events that fell inside the forecast area: no-icing or lighter-than-MOG reports inside a valid "
     "G-AIRMET, divided by all such reports. 0 is best. Also called the false-alarm rate."),
    ("Forecast verification", "PSS", "Peirce Skill Score",
     "POD − POFD. 0 = no better than chance, 1 = perfect, below 0 = worse than chance. Also known as the "
     "Hanssen–Kuipers discriminant. The score used by NOAA GSD-50."),
    ("Forecast verification", "PODy", "Probability of Detection of \"yes\"",
     "Share of icing pilot reports (light or worse) inside a valid advisory at their altitude."),
    ("Forecast verification", "PODy MOD+", "PODy for moderate or greater",
     "Same as PODy, counting only moderate-or-greater icing reports."),
    ("Forecast verification", "PODn", "Probability of Detection of \"no\"",
     "Share of no-icing pilot reports outside every advisory. 1 is best."),
    ("Forecast verification", "TSS", "True Skill Statistic",
     "PODy + PODn − 1, computed from the icing and no-icing reports. Same idea as PSS: 0 = no skill, 1 = perfect."),
    ("Forecast verification", "MOG", "Moderate or greater",
     "Icing reported as light-moderate or worse (light-moderate counts as moderate, as in GSD-50 Table 2.2)."),
    ("Forecast verification", "Hit / miss / false alarm / correct no", "2 × 2 contingency table",
     "Hit = MOG report inside the forecast; miss = MOG report outside; false alarm = lighter or no-icing report "
     "inside; correct no = lighter or no-icing report outside."),
    ("Forecast verification", "Lead (h)", "Forecast lead time",
     "Hours between the forecast's issue cycle and the time it is valid for (G-AIRMETs: 0 to 12 h)."),
    ("Forecast verification", "Area / airspace covered %", "Forecast coverage",
     "Share of the contiguous-US area (or airspace, surface to FL300) inside the product, time-averaged. A product "
     "covering everything would score POD = 1 and POFD = 1, so read the scores together with coverage."),
    # ------------------------------------------------------------ weather products
    ("Weather products", "SIGMET", "Significant Meteorological Information",
     "Warning for one flight information region about severe hazards: severe icing, severe turbulence, "
     "thunderstorms, volcanic ash. International SIGMETs cover the world, e.g. SBCW (Curitiba) in Brazil."),
    ("Weather products", "AIRMET", "Airmen's Meteorological Information",
     "US advisory for hazards below SIGMET level, such as moderate icing, moderate turbulence and low ceilings."),
    ("Weather products", "G-AIRMET", "Graphical AIRMET",
     "US AIRMETs drawn as polygons with base and top altitudes, valid at 3-hourly snapshots out to 12 h, issued "
     "four times a day. The product NOAA GSD-50 verified."),
    ("Weather products", "PIREP", "Pilot report",
     "Weather a pilot reports in flight: icing intensity and type, turbulence, altitude, position. A \"no icing\" "
     "(NEG) report tells where icing was absent."),
    ("Weather products", "METAR", "Meteorological Aerodrome Report",
     "Routine airport weather observation (wind, gusts, visibility, clouds, temperature), usually every 30 or 60 "
     "minutes. Source of the wind used for crosswind."),
    ("Weather products", "FZL", "Freezing level",
     "Altitude of the 0 °C temperature. Many G-AIRMETs use it as their base; its height comes from the contours "
     "issued with the same G-AIRMET."),
    ("Weather products", "FIR", "Flight Information Region",
     "Block of airspace for which one country provides air traffic and weather services, e.g. SBBS Brasília, "
     "SBCW Curitiba, SBRE Recife, SBAZ Amazônica, SBAO Atlântico."),
    ("Weather products", "Model icing potential", "Model-diagnosed icing conditions",
     "Where the weather model (GFS, or Open-Meteo when no GFS grid exists) has −20 to 0 °C and relative humidity "
     "(RH) ≥ 85 %: conditions where icing is possible, with no report or advisory behind it."),
    ("Weather products", "Supercooled liquid (SLW)", "Supercooled liquid water",
     "Cloud droplets still liquid below 0 °C; they freeze on contact with an airframe, so they are what causes icing. "
     "Here: model icing potential where GFS also has cloud liquid water (≥ 0.01 g/kg; ≥ 0.1 g/kg as a rough "
     "proxy for stronger icing). Model cloud water is a grid-box average and is often missing where pilots report icing."),
    ("Weather products", "GAMET", "Area forecast for low-level flights",
     "Brazilian/ICAO text forecast for an FIR below FL100 (or FL150), including moderate icing, which SIGMETs don't "
     "cover. Available through REDEMET."),
    ("Weather products", "TS SIGMET", "Thunderstorm SIGMET",
     "SIGMET for thunderstorms (e.g. EMBD TS, OBSC TS); severe icing inside the cumulonimbus is implied, so tropical "
     "convective icing is usually warned for this way rather than with an icing SIGMET."),
    # ------------------------------------------------------------ flights and wind
    ("Flights and wind", "ADS-B", "Automatic Dependent Surveillance–Broadcast",
     "Aircraft broadcasting their GPS position, altitude and speed; received by the OpenSky Network's ground stations."),
    ("Flights and wind", "ICAO24", "ICAO 24-bit aircraft address",
     "Unique transponder address of one airframe, written in hex (e.g. e48a3b)."),
    ("Flights and wind", "ICAO type code", "Aircraft type designator (ICAO Doc 8643)",
     "Four-character type code, e.g. A320, B738, AT76 (ATR 72-600), E195."),
    ("Flights and wind", "TO / LDG", "Takeoff / landing", "Runway events detected from the ADS-B positions."),
    ("Flights and wind", "Runway confidence", "Runway identification confidence",
     "How sure the match to a runway is. High: track within 15° of the runway heading, measured on the ground roll "
     "or below 600 ft above the airport; medium: within 30°; low: anything else. Crosswind averages use medium or "
     "better by default."),
    ("Flights and wind", "Crosswind / headwind", "Wind components relative to the runway",
     "Crosswind = wind speed × |sin(wind direction − runway heading)|; headwind uses cos (below zero = tailwind). "
     "Gust crosswind uses the METAR gust."),
    ("Flights and wind", "kt", "Knots", "Nautical miles per hour; 1 kt = 1.852 km/h."),
    ("Flights and wind", "UTC", "Coordinated Universal Time", "All times and days in the panel are UTC."),
    # ------------------------------------------------------------ certification and manuals
    ("Certification and manuals", "Maximum demonstrated crosswind", "",
     "Highest crosswind shown during certification flight tests. Usually not a limitation; airlines set their own "
     "limits."),
    ("Certification and manuals", "TCDS", "Type Certificate Data Sheet",
     "Official summary of a certified aircraft type (EASA, FAA, UK CAA). Few TCDS list crosswind values; most refer "
     "to the flight manual."),
    ("Certification and manuals", "AFM", "Aeroplane Flight Manual", "Approved manual with the aircraft's legal limitations and performance."),
    ("Certification and manuals", "FCOM", "Flight Crew Operating Manual", "Manufacturer's operating procedures and performance data for crews."),
    ("Certification and manuals", "FCTM", "Flight Crew Training Manual", "Manufacturer's piloting techniques and guidelines."),
    ("Certification and manuals", "AOM", "Aircraft Operating Manual", "Operator's operating manual for a type."),
    ("Certification and manuals", "POH", "Pilot's Operating Handbook", "Flight manual of a light aircraft (e.g. Cessna, Piper)."),
    ("Certification and manuals", "EASA / FAA / UK CAA", "Aviation safety regulators",
     "European Union Aviation Safety Agency; US Federal Aviation Administration; UK Civil Aviation Authority."),
    ("Certification and manuals", "BEA / BFU / SHK / NTSB / AAIB / CENIPA", "Accident investigation authorities",
     "France, Germany, Sweden, United States, United Kingdom and Brazil."),
    # ------------------------------------------------------------ sources
    ("Sources", "GSD-50", "NOAA Technical Memorandum OAR GSD-50",
     "Wandishin & Etherton (2013): verification of US icing forecasts (G-AIRMET, CIP/FIP) against pilot reports, "
     "January–March 2013. The reference for the Icing history tab."),
    ("Sources", "NOAA / AWC", "National Oceanic and Atmospheric Administration / Aviation Weather Center",
     "Source of METARs, SIGMETs, AIRMETs, G-AIRMETs and PIREPs."),
    ("Sources", "GFS", "Global Forecast System (NOAA)",
     "Global weather model, 0.25° grid (~28 km), read from NOAA's public AWS archive (from 2021): temperature, "
     "humidity and cloud water at 17 pressure levels, every 3 h. Pressure levels are converted to flight levels with "
     "the standard atmosphere."),
    ("Sources", "DECEA / REDEMET", "Departamento de Controle do Espaço Aéreo / Rede de Meteorologia do Comando da Aeronáutica",
     "Brazil's air navigation service and its aviation weather network: issues the Brazilian SIGMETs and GAMETs. "
     "The REDEMET API (free key) gives their full history; NOAA relays the SIGMETs but keeps 30 days."),
    ("Sources", "VAT-Spy FIR boundaries", "",
     "FIR outlines from the VATSIM community's VAT-Spy data (CC BY-SA 4.0), close to but not the official AIP; used "
     "to measure areas per Brazilian FIR."),
    ("Sources", "IEM", "Iowa Environmental Mesonet", "Iowa State University archive of PIREPs and G-AIRMETs used for the long-term record."),
    ("Sources", "OpenSky Network", "", "Research network of ADS-B receivers; source of the aircraft positions and the aircraft database."),
]


def as_rows() -> list[dict]:
    return [{"group": g, "term": t, "expansion": e, "meaning": m} for g, t, e, m in GLOSSARY]
