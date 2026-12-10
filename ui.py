"""Styling, KPI cards and the map figure."""

import html

import numpy as np
import plotly.graph_objects as go

from grid import CLASS_ORDER, CLASSES, COLS, ROWS, FARM_BLOCKS, SOILS, Grid
from farmland import farm_block_layer, farmland_layer
from kpis import Kpi, fmt, heat_layer, retention_layer
from scenarios import Scenario

GREEN_INK, ORANGE_INK, NEUTRAL_INK = "#1F6B52", "#B5541C", "#16211C"
HEAT_COLORS = ["#FDF3EA", "#F7D3B5", "#EFA978", "#D9773F", "#A84A16"]
RET_COLORS = ["#F1F5F4", "#CFE6E1", "#9CCBC2", "#5FA79A", "#2C7A6C"]
LST_BINS = [(-99, 20, "Below 20 °C", "#2C7BB6"), (20, 24, "20–24", "#ABD9E9"), (24, 27, "24–27", "#FFFFBF"),
            (27, 30, "27–30", "#FDD38A"), (30, 33, "30–33", "#F4834F"), (33, 99, "33 °C and above", "#C2252C")]
POP_BINS = [(0, 1, "No residents", "#F2F2EE"), (1, 10, "1–10 per ha", "#E4E1F0"),
            (10, 50, "10–50", "#C3BCE0"), (50, 150, "50–150", "#9A8DCB"),
            (150, 300, "150–300", "#6E5BAF"), (300, 1e9, "300+", "#45317F")]
AIR_BINS = [(-99, 27.5, "Below 27.5 °C", "#4575B4"), (27.5, 27.75, "27.5–27.75", "#ABD9E9"),
            (27.75, 28.0, "27.75–28.0", "#FFFFBF"), (28.0, 28.5, "28.0–28.5", "#FDAE61"),
            (28.5, 99, "28.5 °C and above", "#D73027")]
NEXP_BINS = [(-1, 1, "Below 1 kg N/ha", "#F7FCF5"), (1, 5, "1–5", "#C7E9C0"), (5, 10, "5–10", "#74C476"),
             (10, 20, "10–20", "#31A354"), (20, 1e9, "20 kg N/ha and above", "#00441B")]
SURROGATE_LAYERS = ("Air temperature, hot day", "Nitrogen export")
FARM_COLORS = {0: ("Not farmland", "#E3E6E2"), 1: ("High (class 1)", "#7A4E1D"),
               2: ("Medium (class 2)", "#B9874A"), 3: ("Lower (class 3)", "#E3C68F")}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap');
html, body, [class*="css"], .stApp { font-family: Inter, system-ui, sans-serif; }
.stApp { background: #F4F5F2; color: #16211C; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: #16211C; }
section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #DDE1DC; }
.block-container { padding-top: 3.2rem; max-width: 1480px; }
.app-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 12px 20px; margin-bottom: 4px; }
.app-title { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 24px; }
.chip-warn { padding: 5px 10px; border-radius: 999px; background: #FBEFE6; color: #8A3D12; font-size: 12px; font-weight: 600; }
.kpi .u, .kpi .r { font-size: 11.5px; color: #5B6560; }
.kpi .tags { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 4px; }
.tag { padding: 2px 8px; border-radius: 999px; font-size: 11px; }
.tag-mod { background: #EEF0ED; color: #3D4842; }
.tag-exact { background: #E4EFE9; color: #164F3C; }
.tag-emu { background: #EEF0F8; color: #2D3F7A; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 12px; color: #3D4842; }
.legend span.sw { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -2px; }
.cmp-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 8px 0 16px; }
.cmp-card { background: #FFFFFF; border: 1px solid #DDE1DC; border-radius: 10px; padding: 14px; display: flex; flex-direction: column; gap: 6px; }
.cmp-card .n { font-family: 'Space Grotesk', sans-serif; font-size: 17px; font-weight: 600; color: #16211C; }
.cmp-card .d { font-size: 12.5px; color: #3D4842; line-height: 1.45; }
.cmp-wrap { background: #FFFFFF; border: 1px solid #DDE1DC; border-radius: 12px; overflow-x: auto; margin-bottom: 16px; }
.cmp-table { width: 100%; min-width: 880px; border-collapse: collapse; font-size: 13px; }
.cmp-table th { text-align: left; color: #5B6560; font-size: 12px; font-weight: 600; padding: 14px 16px; border-bottom: 1px solid #DDE1DC; }
.cmp-table td, .cmp-table th[scope=row] { padding: 12px 16px; border-bottom: 1px solid #EEF0ED; vertical-align: top; }
.cmp-table th[scope=row] { color: #16211C; font-size: 13px; font-weight: 500; }
.cmp-table .unit { font-size: 11.5px; color: #5B6560; font-weight: 400; margin-top: 2px; }
.cmp-table .val { font-weight: 600; }
.cmp-table .track { margin-top: 6px; height: 6px; border-radius: 3px; background: #EEF0ED; }
.cmp-table .bar { height: 6px; border-radius: 3px; }
.cmp-notes { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; margin-bottom: 16px; }
.cmp-note { background: #FFFFFF; border: 1px solid #DDE1DC; border-radius: 10px; padding: 16px; }
.cmp-note .h { font-size: 15px; font-weight: 600; color: #16211C; margin-bottom: 6px; }
.cmp-note .p { font-size: 13px; color: #3D4842; line-height: 1.5; }
.st-key-opt_left, .st-key-opt_mid, .st-key-opt_right { background: #FFFFFF; border: 1px solid #DDE1DC; border-radius: 12px; padding: 20px; }
.sec-label { font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: #5B6560; font-weight: 600; margin: 2px 0 4px; }
.card-title { font-family: 'Space Grotesk', sans-serif; font-size: 20px; font-weight: 600; color: #16211C; margin: 0 0 4px; }
.card-sub { font-size: 13px !important; color: #3D4842; line-height: 1.45; margin: 0 0 6px; }
.tiles { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin: 6px 0 14px; }
.tile { background: #F2F8F5; border-radius: 8px; padding: 10px 12px; }
.tile .l { font-size: 12px; color: #3D4842; }
.tile .v { font-family: 'Space Grotesk', sans-serif; font-size: 20px; font-weight: 600; color: #1F6B52; }
.tile .u { font-size: 11.5px; color: #5B6560; }
.measures-h { font-size: 13px; font-weight: 600; color: #16211C; margin-bottom: 6px; }
.measures { list-style: none; margin: 0 0 10px !important; padding: 0 !important; }
.measures li, .measures li span, .measures li b { font-size: 13px !important; margin: 0 !important; line-height: 1.35; }
.measures li { display: flex; justify-content: space-between; gap: 12px; padding: 7px 0; border-bottom: 1px solid #EEF0ED; }
.measures li:last-child { border-bottom: none; }
.measures b { font-weight: 600; white-space: nowrap; }
.foot-note { text-align: center; font-size: 12px !important; color: #5B6560; margin-top: 10px; }
.small-note { font-size: 12px !important; color: #5B6560; line-height: 1.45; }
/* ---------- layout v1.1: full-width map, results below ---------- */
:root { --ink: #16211C; --ink2: #3D4842; --muted: #5B6560; --line: #DDE1DC; --soft: #EEF0ED; --green: #1F6B52; --card: #FFFFFF;
        --shadow: 0 1px 2px rgba(22,33,28,.05), 0 4px 14px rgba(22,33,28,.05); }
.block-container { padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1560px; }
/* header */
.app-bar { padding: 6px 0 2px; }
.app-title { font-size: 26px; letter-spacing: -.01em; }
/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: 10px 16px; border-radius: 8px 8px 0 0; font-weight: 500; color: var(--ink2); }
.stTabs [data-baseweb="tab"]:hover { background: var(--soft); color: var(--ink); }
.stTabs [aria-selected="true"] { color: var(--green) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--green); height: 3px; border-radius: 3px; }
/* cards used as containers */
.st-key-map_toolbar, .st-key-map_card, .st-key-engine_card {
  background: var(--card); border: 1px solid var(--line); border-radius: 14px; box-shadow: var(--shadow); }
.st-key-map_toolbar { padding: 14px 20px 6px; margin-top: 6px; }
.st-key-map_card { padding: 18px 20px 14px; }
.st-key-engine_card { padding: 18px 20px; }
.st-key-map_card [data-testid="stPlotlyChart"] { border-radius: 10px; overflow: hidden; border: 1px solid var(--soft); }
/* section headings between cards */
.section-head { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 4px 16px;
  margin: 26px 0 10px; padding-bottom: 8px; border-bottom: 1px solid var(--line); }
.section-head .card-title { margin: 0; font-size: 22px; }
.section-head .card-sub { margin: 0; color: var(--muted); }
/* KPI cards: a responsive grid under the map */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 14px; margin: 4px 0 10px; }
.kpi { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 16px 16px 14px; display: flex;
  flex-direction: column; gap: 4px; box-shadow: var(--shadow); transition: transform .12s ease, box-shadow .12s ease; }
.kpi:hover { transform: translateY(-2px); box-shadow: 0 2px 4px rgba(22,33,28,.06), 0 10px 24px rgba(22,33,28,.08); }
.kpi .t { font-size: 12.5px; font-weight: 600; color: var(--ink2); line-height: 1.3; min-height: 33px; }
.kpi .v { font-family: 'Space Grotesk', sans-serif; font-size: 28px; font-weight: 600; line-height: 1.15; }
.kpi .r { line-height: 1.4; }
.kpi .tags { margin-top: auto; padding-top: 8px; }
/* legend chips */
.legend { margin-top: 8px; padding: 8px 4px 0; border-top: 1px solid var(--soft); }
/* sidebar */
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
  font-size: 19px !important; margin-top: 10px; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 1.2rem; }
/* buttons and inputs */
.stButton > button, .stDownloadButton > button, [data-testid="stPopover"] button {
  border-radius: 10px; border: 1px solid var(--line); font-weight: 500; transition: all .12s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--green); color: var(--green); background: #F2F8F5; }
.stButton > button[kind="primary"] { background: var(--green); border-color: var(--green); color: #fff; }
[data-baseweb="select"] > div, [data-testid="stNumberInput"] input { border-radius: 10px !important; }
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
@media (max-width: 900px) {
  .kpi-grid { grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); }
  .st-key-map_toolbar, .st-key-map_card, .st-key-engine_card { padding: 12px; }
}
/* ---------- title banner and intro ---------- */
.st-key-hero { background: linear-gradient(120deg, #123F31 0%, #1F6B52 55%, #2E8A6A 100%); border-radius: 16px;
  padding: 26px 30px 24px; box-shadow: 0 8px 28px rgba(18,63,49,.22); position: relative; overflow: hidden; }
.st-key-hero::after { content: ""; position: absolute; right: -60px; top: -80px; width: 320px; height: 320px; border-radius: 50%;
  background: radial-gradient(circle, rgba(255,255,255,.14) 0%, rgba(255,255,255,0) 70%); pointer-events: none; }
.st-key-hero .app-title { color: #FFFFFF; font-size: 34px; }
.st-key-hero .chip-warn { background: rgba(255,255,255,.16); color: #FFE7D3; border: 1px solid rgba(255,255,255,.25); }
.hero-kicker { font-size: 11.5px; letter-spacing: .09em; text-transform: uppercase; color: #BFE3D3; font-weight: 600; margin-bottom: 4px; }
.hero-sub { color: #DCEFE6; font-size: 14.5px; margin-top: 6px; }
.st-key-hero [data-testid="stPopover"] button { background: rgba(255,255,255,.12); color: #FFFFFF; border-color: rgba(255,255,255,.35); }
.st-key-hero [data-testid="stPopover"] button:hover { background: rgba(255,255,255,.22); }
.intro-lead { font-size: 15.5px !important; color: var(--ink); line-height: 1.55; margin: 2px 0 14px !important; max-width: 980px; }
.intro-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }
.intro-card { background: #F7F9F6; border: 1px solid var(--soft); border-radius: 12px; padding: 14px 18px 8px; }
.intro-card ol, .intro-card ul { margin: 6px 0 6px 0 !important; padding-left: 20px !important; }
.intro-card li { font-size: 13.5px !important; line-height: 1.5; color: var(--ink2); margin-bottom: 6px !important; }
.intro-card b { color: var(--ink); font-weight: 600; }
ul.measure-list { list-style: none; padding-left: 0 !important; }
.measure-list .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 8px; vertical-align: 1px; }
[data-testid="stExpander"] { background: var(--card); border: 1px solid var(--line); border-radius: 14px; box-shadow: var(--shadow); margin-top: 14px; }
[data-testid="stExpander"] details { border: none; }
[data-testid="stExpander"] summary p { font-weight: 600; }
/* basemap radio on one line; data tables wrap instead of scrolling sideways */
.st-key-map_toolbar [role="radiogroup"] { flex-wrap: nowrap !important; gap: 14px; }
.st-key-map_toolbar [role="radiogroup"] label { white-space: nowrap; margin-right: 0; }
table.src-table { width: 100%; border-collapse: separate; border-spacing: 0; background: var(--card); border: 1px solid var(--line);
  border-radius: 12px; overflow: hidden; box-shadow: var(--shadow); font-size: 13.5px; table-layout: fixed; }
table.src-table th { background: #F2F5F1; color: var(--ink2); font-weight: 600; text-align: left; padding: 10px 14px;
  border-bottom: 1px solid var(--line); }
table.src-table td { padding: 10px 14px; vertical-align: top; color: var(--ink); border-bottom: 1px solid var(--soft);
  white-space: normal; word-wrap: break-word; line-height: 1.45; }
table.src-table tr:last-child td { border-bottom: none; }
table.src-table th:nth-child(1) { width: 20%; } table.src-table th:nth-child(2) { width: 42%; }
table.src-table th:nth-child(3) { width: 22%; } table.src-table th:nth-child(4) { width: 16%; }
/* map legend under the map: larger swatches and text, grouped */
.legend { display: flex; flex-direction: column; gap: 12px; margin-top: 12px; padding: 14px 4px 2px;
  border-top: 1px solid var(--soft); font-size: 14.5px !important; color: var(--ink); }
.legend .lg-group { display: flex; flex-wrap: wrap; align-items: baseline; gap: 8px 22px; }
.legend .lg-head { font-size: 11.5px; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); font-weight: 600;
  min-width: 150px; }
.legend .lg-items { display: flex; flex-wrap: wrap; gap: 10px 22px; flex: 1; }
.legend .lg-item { display: inline-flex; align-items: center; white-space: nowrap; }
.legend span.sw { width: 20px; height: 20px; border-radius: 5px; margin-right: 9px; box-shadow: inset 0 0 0 1px rgba(0,0,0,.08); }
.legend span.sw-changed { background: #FFFFFF; box-shadow: inset 0 0 0 2.5px #16211C; }
.legend .ln { display: inline-flex; align-items: center; justify-content: center; width: 34px; height: 20px; margin-right: 9px;
  background: #2B3530; border-radius: 5px; }
.legend .ln span { display: block; width: 24px; height: 3px; border-radius: 2px; }
.legend .dt { display: inline-block; width: 14px; height: 14px; border-radius: 50%; margin: 0 12px 0 3px;
  box-shadow: 0 0 0 2px #FFFFFF, 0 0 0 3px rgba(0,0,0,.15); }
/* result cards: larger text, plain-language line */
.kpi { padding: 18px 18px 16px !important; gap: 6px !important; }
.kpi .t { font-size: 15px !important; min-height: 38px !important; color: var(--ink) !important; }
.kpi .v { font-size: 34px !important; }
.kpi .u { font-size: 13.5px !important; color: var(--muted) !important; }
.kpi .m { font-size: 14.5px; line-height: 1.4; color: var(--ink); padding: 8px 10px; background: #F5F7F4; border-radius: 8px; margin: 4px 0 2px; }
.kpi .m b { font-weight: 700; margin-right: 2px; }
.kpi .m b.better { color: #1F6B52; } .kpi .m b.worse { color: #B5541C; } .kpi .m b.same { color: #5B6560; }
.kpi .r { font-size: 13px !important; line-height: 1.5 !important; color: var(--ink2) !important; }
.tag { font-size: 12px !important; padding: 3px 10px !important; }
.kpi-grid { grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)) !important; gap: 16px !important; }
/* sidebar: always open, Run analysis button stays in view while scrolling the levers */
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"],
[data-testid="stSidebarHeader"] button { display: none !important; }
section[data-testid="stSidebar"] { min-width: 360px !important; max-width: 360px !important; transform: none !important; visibility: visible !important; }
section[data-testid="stSidebar"] [data-testid="stForm"] [data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]),
section[data-testid="stSidebar"] [data-testid="stForm"] div:has(> [data-testid="stFormSubmitButton"]) {
  position: sticky; bottom: 0; z-index: 10; padding: 12px 0 14px; background: linear-gradient(to bottom, rgba(255,255,255,0), #FFFFFF 35%); }
section[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button { height: 48px; font-size: 16px; font-weight: 600;
  background: #1F6B52; border-color: #1F6B52; color: #FFFFFF; box-shadow: 0 4px 14px rgba(31,107,82,.30); }
section[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button:hover { background: #18573F; color: #FFFFFF; }
.run-hint { font-size: 13px; color: var(--ink2); background: #EEF5F1; border-left: 3px solid #1F6B52; padding: 8px 10px;
  border-radius: 6px; margin: 4px 0 10px; }
/* main area fills the space next to the sidebar: no wide side gutters */
.block-container, [data-testid="stMainBlockContainer"] { max-width: none !important; padding-left: 1.6rem !important;
  padding-right: 1.6rem !important; }
/* compare table: larger text, baseline column shows today's level */
.cmp-table { font-size: 15px !important; }
.cmp-table th { font-size: 14px !important; color: var(--ink2) !important; }
.cmp-table th[scope=col] { font-size: 15px !important; color: var(--ink) !important; }
.cmp-table th[scope=row] { font-size: 15px !important; font-weight: 600 !important; }
.cmp-table .unit { font-size: 13px !important; }
.cmp-table .val { font-size: 16px; }
.cmp-table td.today { background: #F7F9F6; }
.cmp-table td.today .val { color: var(--ink2); font-weight: 500; font-size: 14.5px; }
.cmp-table .track, .cmp-table .bar { height: 8px !important; border-radius: 4px !important; }
.cmp-card .n { font-size: 19px !important; } .cmp-card .d { font-size: 14px !important; }
.cmp-note .h { font-size: 17px !important; } .cmp-note .p { font-size: 14.5px !important; }
.cmp-table { table-layout: fixed; }
.cmp-table td.today .val { font-size: 14px; line-height: 1.4; }
/* optimiser: three cards of equal height, larger text */
[data-testid="stHorizontalBlock"]:has(.st-key-opt_left) { align-items: stretch; }
[data-testid="stHorizontalBlock"]:has(.st-key-opt_left) > [data-testid="stColumn"] > div,
[data-testid="stHorizontalBlock"]:has(.st-key-opt_left) > [data-testid="stColumn"] > div > div { height: 100%; }
.st-key-opt_left, .st-key-opt_mid, .st-key-opt_right { height: 100%; box-shadow: var(--shadow); border-radius: 14px !important;
  padding: 22px !important; }
.st-key-opt_left [data-testid="stWidgetLabel"] p, .st-key-opt_left label p { font-size: 14.5px !important; }
.st-key-opt_mid .card-sub { font-size: 14px !important; line-height: 1.5; }
.tile { padding: 14px 14px 12px !important; border-radius: 10px !important; background: #F5F7F4 !important; }
.tile .l { font-size: 13.5px !important; font-weight: 600; }
.tile .v { font-size: 30px !important; }
.tile .u { font-size: 12.5px !important; }
.measures-h { font-size: 14.5px !important; margin-top: 4px; }
.measures li, .measures li span, .measures li b { font-size: 14.5px !important; }
.measures li { padding: 9px 0 !important; }
.measures .dot { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 8px; vertical-align: 0; }
.budget { margin: 6px 0 10px; }
.budget .bl { display: flex; justify-content: space-between; font-size: 14.5px; margin-bottom: 6px; }
.budget .track { height: 8px; border-radius: 4px; background: #EEF0ED; }
.budget .bar { height: 8px; border-radius: 4px; background: #1F6B52; }
</style>
"""


# Plain-language reading of each card's number: (if the value is negative, if positive). {v} is the size.
MEANINGS = {
    "flux": ("{v} tCO₂e a year less released than today", "{v} tCO₂e a year more released than today"),
    "stock": ("{v} t CO₂ lost from trees and soil", "{v} t CO₂ more stored in trees and soil"),
    "avoided": ("{v} tCO₂e a year more car emissions", "{v} tCO₂e a year of car emissions avoided"),
    "cool": ("{v} °C cooler where people live", "{v} °C warmer where people live"),
    "hot": ("{v} fewer residents live in the hottest places", "{v} more residents live in the hottest places"),
    "nexp": ("{v} kg less nitrogen reaching streams each year", "{v} kg more nitrogen reaching streams each year"),
    "qloss": ("{v} weighted ha of arable land gained", "{v} weighted ha of arable land lost"),
    "take": ("{v} ha of built land returned to nature", "{v} ha of undeveloped land built on"),
}


def kpi_meaning(k: Kpi) -> str:
    """'Better' or 'Worse' than today, and what the number means, in words."""
    if abs(k.central) < 0.5 * 10 ** -k.decimals:
        return '<b class="same">No change</b> from today'
    better = (k.central < 0) == k.lower_is_better
    neg, pos = MEANINGS.get(k.key, ("{v} lower than today", "{v} higher than today"))
    text = (neg if k.central < 0 else pos).format(v=fmt(abs(k.central), k.decimals).lstrip("+"))
    word = '<b class="better">Better</b>' if better else '<b class="worse">Worse</b>'
    return f"{word} · {html.escape(text)}"


def kpi_cards(kpis: list[Kpi], emulated_error: str = "error not available") -> str:
    out = ['<div class="kpi-grid">']
    for k in kpis:
        if abs(k.central) < 1e-9:
            ink = NEUTRAL_INK
        else:
            ink = GREEN_INK if (k.central < 0) == k.lower_is_better else ORANGE_INK
        if k.low == k.high == k.central:
            rng = k.note or "exact count"
        else:
            rng = f"{fmt(k.low, k.decimals)} to {fmt(k.high, k.decimals)}"
            if k.note:
                rng += f" · {k.note}"
        if k.method == "Exact":
            method_tag = ""
        elif k.method == "Emulated":
            method_tag = f'<span class="tag tag-emu">Emulated · test {html.escape(k.error or emulated_error)}</span>'
        else:
            method_tag = f'<span class="tag tag-emu">{html.escape(k.method)}</span>'
        out.append(
            f'<div class="kpi"><span class="t">{html.escape(k.title)}</span>'
            f'<span class="v" style="color:{ink}">{fmt(k.central, k.decimals)}</span>'
            f'<span class="u">{html.escape(k.unit)}</span>'
            f'<span class="m">{kpi_meaning(k)}</span>'
            f'<span class="r">{html.escape(rng)}</span>'
            f'<div class="tags"><span class="tag tag-mod">{html.escape(k.module)}</span>{method_tag}</div></div>'
        )
    out.append("</div>")
    return "".join(out)


def map_features(municipality: str, basemap: str, stations=None) -> list[tuple[str, str, str]]:
    """Legend entries for the lines and points drawn on the real map: (label, kind, colour)."""
    sat = basemap == "Satellite"
    items = [(f"{municipality} municipality", "line", "#FFFFFF" if sat else "#3D4842"),
             ("Study area", "line", "#FFD84D" if sat else "#1F6B52")]
    if stations is not None and len(stations):
        kinds = set(stations["type"])
        items += [(lbl, "dot", col) for k, (lbl, col, _) in STATION_STYLES.items() if k in kinds]
    return items


def legend_html(layer: str, features: list[tuple[str, str, str]] | None = None) -> str:
    if layer == "Land cover":
        items = [(CLASSES[c][0], CLASSES[c][1]) for c in CLASS_ORDER]
    elif layer == "Heat mitigation (HMI)":
        items = [("Coolest", HEAT_COLORS[0]), ("", HEAT_COLORS[2]), ("Hottest", HEAT_COLORS[4])]
    elif layer == "Nutrient retention":
        items = [("Low retention", RET_COLORS[0]), ("", RET_COLORS[2]), ("High retention", RET_COLORS[4]), ("Water", "#5C93BF")]
    elif layer == "Soil type":
        items = [SOILS[k] for k in SOILS]
    elif layer == "Farmland (field blocks)":
        items = [FARM_BLOCKS[k] for k in (1, 2, 3, 4, 0)]
    elif layer == "Residents":
        items = [(name, col) for _, _, name, col in POP_BINS]
    elif layer == "Surface temperature (summer)":
        items = [(name, col) for _, _, name, col in LST_BINS]
    elif layer == "Air temperature, hot day":
        items = [(name, col) for _, _, name, col in AIR_BINS]
    elif layer == "Nitrogen export":
        items = [(name, col) for _, _, name, col in NEXP_BINS]
    else:
        items = [FARM_COLORS[i] for i in (1, 2, 3, 0)]
    parts = [f'<span class="lg-item"><span class="sw" style="background:{c}"></span>{html.escape(n)}</span>'
             if n else f'<span class="lg-item"><span class="sw" style="background:{c}"></span></span>' for n, c in items]
    parts.append('<span class="lg-item"><span class="sw sw-changed"></span>Changed cell</span>')
    out = f'<div class="lg-group"><div class="lg-head">{html.escape(layer)}</div><div class="lg-items">{"".join(parts)}</div></div>'
    if features:
        fp = []
        for n, kind, c in features:
            r, g, b = _hex_rgb(c)
            pill = "#2B3530" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#E6EAE5"  # keep light lines visible
            mark = (f'<span class="ln" style="background:{pill}"><span style="background:{c}"></span></span>' if kind == "line"
                    else f'<span class="dt" style="background:{c}"></span>')
            fp.append(f'<span class="lg-item">{mark}{html.escape(n)}</span>')
        out += f'<div class="lg-group"><div class="lg-head">On the map</div><div class="lg-items">{"".join(fp)}</div></div>'
    return f'<div class="legend">{out}</div>'


def _discrete_scale(colors: list[str]) -> list:
    n = len(colors)
    scale = []
    for i, c in enumerate(colors):
        scale += [[i / n, c], [(i + 1) / n, c]]
    return scale


def map_figure(grid: Grid, sc: Scenario, layer: str, swipe_pct: int, outline: bool, roofs: int) -> go.Figure:
    split = int(round(swipe_pct / 100 * COLS))
    col_idx = np.arange(COLS)[None, :].repeat(ROWS, 0)
    show_scen = col_idx >= split
    shown = np.where(show_scen, sc.cls, grid.cls)
    names = np.vectorize(lambda c: CLASSES[c][0])(shown)
    changed_txt = np.where(sc.changed & show_scen, "changed in scenario", "unchanged")
    side = np.where(show_scen, "Scenario", "Baseline")
    text = np.char.add(np.char.add(np.char.add(side.astype(str), " · "), names.astype(str)),
                       np.char.add("<br>", changed_txt.astype(str)))

    bg = "#FFFFFF"
    if layer == "Land cover":
        idx = np.vectorize(CLASS_ORDER.index)(shown)
        z = idx + 0.5
        colors = [CLASSES[c][1] for c in CLASS_ORDER]
        trace = go.Heatmap(z=z, zmin=0, zmax=len(colors), colorscale=_discrete_scale(colors), showscale=False,
                           text=text, hovertemplate="%{text}<extra></extra>", xgap=1, ygap=1)
    elif layer == "Heat mitigation (HMI)":
        z = np.where(show_scen, heat_layer(grid, sc.cls, roofs), heat_layer(grid, grid.cls, 0))
        trace = go.Heatmap(z=z, zmin=0, zmax=1, colorscale=[[i / 4, c] for i, c in enumerate(HEAT_COLORS)],
                           showscale=False, text=text, hovertemplate="%{text}<br>heat index %{z:.2f}<extra></extra>",
                           xgap=1, ygap=1)
    elif layer == "Nutrient retention":
        z = np.where(show_scen, retention_layer(sc.cls), retention_layer(grid.cls))
        bg = "#5C93BF"  # water cells are blank and show the water colour through
        trace = go.Heatmap(z=z, zmin=0, zmax=1, colorscale=[[i / 4, c] for i, c in enumerate(RET_COLORS)],
                           showscale=False, text=text, hovertemplate="%{text}<br>retention %{z:.2f}<extra></extra>",
                           xgap=1, ygap=1)
    else:
        z = np.where(show_scen, farmland_layer(grid, sc.cls), farmland_layer(grid, grid.cls)) + 0.5
        colors = [FARM_COLORS[i][1] for i in range(4)]
        trace = go.Heatmap(z=z, zmin=0, zmax=4, colorscale=_discrete_scale(colors), showscale=False,
                           text=text, hovertemplate="%{text}<extra></extra>", xgap=1, ygap=1)

    fig = go.Figure(trace)
    if outline:
        rr, cc = np.where(sc.changed & show_scen)
        fig.add_trace(go.Scatter(x=cc, y=rr, mode="markers", hoverinfo="skip", showlegend=False,
                                 marker=dict(symbol="square-open", size=9, color="#16211C", line=dict(width=1.5))))
    if 0 < split < COLS:
        fig.add_shape(type="line", x0=split - 0.5, x1=split - 0.5, y0=-0.5, y1=ROWS - 0.5,
                      line=dict(color="#16211C", width=3))
        fig.add_annotation(x=split - 0.5, y=-0.5, yshift=12, text="◂ Baseline | Scenario ▸", showarrow=False,
                           font=dict(size=12, color="#16211C"), bgcolor="#FFFFFF")
    fig.update_xaxes(visible=False, range=[-0.5, COLS - 0.5], constrain="domain")
    fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x", scaleratio=1, constrain="domain")
    fig.update_layout(margin=dict(l=0, r=0, t=24, b=0), plot_bgcolor=bg, paper_bgcolor="#FFFFFF",
                      height=440, dragmode=False)
    return fig


SLOT_COLORS = ["#9AA39E", "#5C93BF", "#4F8F5F", "#B5541C"]


def scenario_cards_html(cards: list[tuple[str, str]]) -> str:
    """cards: (name, description); colour follows the slot order."""
    parts = [f'<div class="cmp-card" style="border-top: 4px solid {SLOT_COLORS[i % 4]}">'
             f'<span class="n">{html.escape(n)}</span><span class="d">{html.escape(d)}</span></div>'
             for i, (n, d) in enumerate(cards)]
    return f'<div class="cmp-cards">{"".join(parts)}</div>'


def compare_table_html(names: list[str], rows: list[tuple], base_cols: list[int] | None = None) -> str:
    """rows: (indicator, unit, change per scenario, lower_is_better, decimals[, today's level in words]).
    Columns in base_cols are the baseline: they show today's level instead of a change of zero."""
    base_cols = set(base_cols or [])
    # Fixed widths: indicator 22%, baseline 14%, the scenarios share the rest.
    n_scen = max(len(names) - len(base_cols), 1)
    w_scen = (100 - 22 - 14 * len(base_cols)) / n_scen
    head = "".join(f'<th scope="col" style="width:{14 if i in base_cols else w_scen:.1f}%">{html.escape(n)}'
                   f'{"<div class=unit>today</div>" if i in base_cols else "<div class=unit>change from today</div>"}</th>'
                   for i, n in enumerate(names))
    body = []
    for row in rows:
        title, unit, vals, lower, dec = row[:5]
        today = row[5] if len(row) > 5 else ""
        vmax = max((abs(v) for i, v in enumerate(vals) if i not in base_cols), default=0) or 1
        cells = []
        for i, v in enumerate(vals):
            if i in base_cols:
                cells.append(f'<td class="today"><div class="val">{html.escape(today or "reference")}</div></td>')
                continue
            if abs(v) < 1e-9:
                ink, text = "#5B6560", "0"
            else:
                ink, text = (GREEN_INK if (v < 0) == lower else ORANGE_INK), fmt(v, dec)
            width = round(abs(v) / vmax * 100)
            cells.append(f'<td><div class="val" style="color:{ink}">{text}</div>'
                         f'<div class="track"><div class="bar" style="width:{width}%;background:{ink}"></div></div></td>')
        body.append(f'<tr><th scope="row">{html.escape(title)}<div class="unit">{html.escape(unit)}</div></th>'
                    f'{"".join(cells)}</tr>')
    return (f'<div class="cmp-wrap"><table class="cmp-table"><thead><tr><th scope="col" style="width:22%">Indicator</th>'
            f'{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def notes_html(notes: list[tuple[str, str]]) -> str:
    parts = [f'<div class="cmp-note"><div class="h">{html.escape(h)}</div><div class="p">{html.escape(p)}</div></div>'
             for h, p in notes]
    return f'<div class="cmp-notes">{"".join(parts)}</div>'


def selected_panel_html(carbon: float, heat: float, wet: float, trees: float, roofs: float, infill: float,
                        land: float, budget: int) -> str:
    """carbon and heat are gains over growth alone (positive = better)."""
    def tile(label, v, unit, dec=0):
        ink = GREEN_INK if v > 0 else (ORANGE_INK if v < 0 else NEUTRAL_INK)
        word = "better" if v > 0 else ("worse" if v < 0 else "same")
        return (f'<div class="tile"><div class="l">{label}</div><div class="v" style="color:{ink}">{fmt(v, dec)}</div>'
                f'<div class="u">{unit} · {word} than growth alone</div></div>')
    pct = min(100, round(100 * land / budget)) if budget else 0
    return (
        '<div class="sec-label">Selected placement</div>'
        '<div class="card-title" style="margin-bottom:10px">What this option does</div>'
        '<div class="tiles">'
        + tile("Carbon benefit", carbon, "tCO₂e a year")
        + tile("Heat relief", heat, "residents")
        + '</div><div class="measures-h">Measures</div><ul class="measures">'
        f'<li><span><i class="dot" style="background:#6FB3A8"></i>Wetlands on farmland near water</span><b>{wet:.0f} ha</b></li>'
        f'<li><span><i class="dot" style="background:#4F8F5F"></i>Street and park trees, hottest blocks</span><b>{trees:.0f} ha</b></li>'
        f'<li><span><i class="dot" style="background:#8FBF6A"></i>Green roofs, flat roofs in the centre</span><b>{roofs:.0f} ha</b></li>'
        f'<li><span><i class="dot" style="background:#B2182B"></i>Infill near stations</span><b>{infill:.0f}%</b></li>'
        '</ul>'
        f'<div class="budget"><div class="bl"><span>Land used</span><b>{land:.0f} of {budget} ha</b></div>'
        f'<div class="track"><div class="bar" style="width:{pct}%"></div></div></div>'
        '<p class="small-note">Central values. Load it as a scenario to see ranges and test errors on the Map tab.</p>'
    )


def _rings(geom):
    """Exterior and interior rings of a (Multi)Polygon as lon/lat lists separated by None."""
    lons, lats = [], []
    polys = getattr(geom, "geoms", [geom])
    for p in polys:
        for ring in [p.exterior, *p.interiors]:
            xs, ys = ring.xy
            lons += list(xs) + [None]
            lats += list(ys) + [None]
    return lons, lats


SATELLITE_TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
SATELLITE_CREDIT = "Imagery: Esri, Maxar, Earthstar Geographics and the GIS user community"


def study_area_map(study, municipality_geom, basemap: str = "Map") -> go.Figure:
    """Real basemap (OpenStreetMap) with the municipality outline and the study area."""
    import geopandas as gpd
    muni = gpd.GeoSeries([municipality_geom], crs=3006).to_crs(4326).iloc[0]
    area = gpd.GeoSeries([study.geometry], crs=3006).to_crs(4326).iloc[0]
    fig = go.Figure()
    lon, lat = _rings(muni)
    fig.add_trace(go.Scattermap(lon=lon, lat=lat, mode="lines", name=f"{study.municipality} municipality",
                                line=dict(color="#3D4842", width=2), hoverinfo="skip"))
    lon, lat = _rings(area)
    fig.add_trace(go.Scattermap(lon=lon, lat=lat, mode="lines", fill="toself", name="Study area",
                                fillcolor="rgba(31,107,82,0.18)", line=dict(color="#1F6B52", width=3),
                                hoverinfo="skip"))
    minx, miny, maxx, maxy = area.bounds
    span = max(maxx - minx, (maxy - miny) * 1.8)
    zoom = float(np.clip(np.log2(360 / max(span, 1e-4)) - 0.6, 3, 15))
    centre = dict(lon=(minx + maxx) / 2, lat=(miny + maxy) / 2)
    if basemap == "Satellite":
        map_cfg = dict(style="white-bg", center=centre, zoom=zoom,
                       layers=[dict(sourcetype="raster", source=[SATELLITE_TILES], below="traces",
                                    sourceattribution=SATELLITE_CREDIT)])
        fig.update_traces(selector=dict(name=f"{study.municipality} municipality"), line=dict(color="#FFFFFF", width=2))
        fig.update_traces(selector=dict(name="Study area"), line=dict(color="#FFD84D", width=3),
                          fillcolor="rgba(255,216,77,0.15)")
        legend_style = dict(bgcolor="rgba(22,33,28,0.75)", font=dict(color="#FFFFFF"))
    else:
        map_cfg = dict(style="open-street-map", center=centre, zoom=zoom)
        legend_style = dict(bgcolor="rgba(255,255,255,0.85)")
    fig.update_layout(map=map_cfg,
                      margin=dict(l=0, r=0, t=0, b=0), height=360,
                      legend=dict(orientation="h", y=0.02, x=0.01, **legend_style))
    return fig


def _hex_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def grid_overlay_png(grid, sc, layer: str, swipe_pct: int, outline: bool, roofs: int, scale: int = 3) -> tuple:
    """RGBA picture of the grid: baseline left of the swipe line, scenario right. Returns (data URI, split column)."""
    import base64
    from io import BytesIO

    from PIL import Image

    nr, nc = grid.cls.shape
    split = int(round(swipe_pct / 100 * nc))
    show_scen = np.arange(nc)[None, :].repeat(nr, 0) >= split
    shown = np.where(show_scen, sc.cls, grid.cls)
    rgba = np.zeros((nr, nc, 4), dtype=np.uint8)
    if layer == "Land cover":
        for code, (_, col) in CLASSES.items():
            rgba[shown == code, :3] = _hex_rgb(col)
    elif layer == "Heat mitigation (HMI)":
        v = np.where(show_scen, heat_layer(grid, sc.cls, roofs), heat_layer(grid, grid.cls, 0))
        idx = np.clip(np.nan_to_num(v * 5, nan=0).astype(int), 0, 4)
        for i, col in enumerate(HEAT_COLORS):
            rgba[idx == i, :3] = _hex_rgb(col)
    elif layer == "Nutrient retention":
        v = np.where(show_scen, retention_layer(sc.cls), retention_layer(grid.cls))
        idx = np.clip(np.nan_to_num(v * 5, nan=0).astype(int), 0, 4)
        for i, col in enumerate(RET_COLORS):
            rgba[idx == i, :3] = _hex_rgb(col)
        rgba[np.isnan(v), :3] = _hex_rgb("#5C93BF")
    elif layer == "Soil type":  # the soil does not change between baseline and scenario
        for code, (_, col) in SOILS.items():
            rgba[grid.soil == code, :3] = _hex_rgb(col)
    elif layer == "Surface temperature (summer)":
        from kpis import scenario_lst
        t = np.where(show_scen, scenario_lst(grid, sc.cls, roofs), grid.lst)
        for lo, hi, _, col in LST_BINS:
            rgba[(t >= lo) & (t < hi), :3] = _hex_rgb(col)
    elif layer in SURROGATE_LAYERS:
        import surrogate
        b = surrogate.bundle(grid)
        key, bins = ("t_air", AIR_BINS) if layer == "Air temperature, hot day" else ("n_exp", NEXP_BINS)
        scen_map = surrogate.predict(grid, sc.cls, roofs, b)[key]
        v = np.where(show_scen, scen_map, b.static[key])
        for lo, hi, _, col in bins:
            rgba[(v >= lo) & (v < hi), :3] = _hex_rgb(col)
        rgba[~np.isfinite(v), :3] = _hex_rgb("#D9D9D9")
    elif layer == "Residents":
        from scenarios import RESIDENTS_PER_CELL
        new = np.zeros(grid.cls.shape)
        new[(sc.cls == 1) & (grid.cls == 2)] = RESIDENTS_PER_CELL  # infill: low-density to dense
        new[sc.edge_mask] = RESIDENTS_PER_CELL
        p = grid.pop["pop_total"] + np.where(show_scen, new, 0)
        for lo, hi, _, col in POP_BINS:
            rgba[(p >= lo) & (p < hi), :3] = _hex_rgb(col)
        rgba[p < 1, :3] = _hex_rgb(POP_BINS[0][3])
    elif layer == "Farmland (field blocks)":
        f = np.where(show_scen, farm_block_layer(grid, sc.cls), grid.farm)
        for code, (_, col) in FARM_BLOCKS.items():
            rgba[f == code, :3] = _hex_rgb(col)
    else:
        q = np.where(show_scen, farmland_layer(grid, sc.cls), farmland_layer(grid, grid.cls))
        for i in range(4):
            rgba[q == i, :3] = _hex_rgb(FARM_COLORS[i][1])
    visible = grid.mask & (grid.soil > 0) if layer == "Soil type" else grid.mask
    rgba[..., 3] = np.where(visible, 255, 0)

    big = rgba.repeat(scale, 0).repeat(scale, 1)
    if outline:  # dark ring around changed cells on the scenario side
        ch = (sc.changed & show_scen).repeat(scale, 0).repeat(scale, 1)
        ring = ch.copy()
        ring[scale // 2::scale, :] = False
        ring[:, scale // 2::scale] = False
        big[ch & ring, :3] = _hex_rgb("#16211C")
    if 0 < split < nc:
        inside = grid.mask.any(axis=1).repeat(scale)
        big[inside, split * scale:split * scale + 2, :] = (22, 33, 28, 255)
    buf = BytesIO()
    Image.fromarray(big, "RGBA").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), split


STATION_STYLES = {"rail": ("Rail station", "#6A3D9A", 11), "metro": ("Metro station", "#1F5FA8", 10),
                  "tram": ("Tram / light rail", "#17A2B8", 8), "bus": ("Bus terminal", "#E08E0B", 9)}


def real_grid_map(grid, sc, layer: str, swipe_pct: int, outline: bool, roofs: int, basemap: str,
                  study, municipality_geom, opacity: float = 0.8, stations=None, draw: bool = False) -> go.Figure:
    """The grid as a picture on a real basemap, with the study area and municipality outlines."""
    from pyproj import Transformer

    nr, nc = grid.cls.shape
    uri, _ = grid_overlay_png(grid, sc, layer, swipe_pct, outline, roofs)
    to_ll = Transformer.from_crs(3006, 4326, always_xy=True)
    xl, xr, yt, yb = grid.x0, grid.x0 + nc * grid.cell, grid.y0, grid.y0 - nr * grid.cell
    corners = [list(to_ll.transform(x, y)) for x, y in [(xl, yt), (xr, yt), (xr, yb), (xl, yb)]]

    fig = study_area_map(study, municipality_geom, basemap)
    if stations is not None and len(stations):
        st = stations.to_crs(4326)
        styles = STATION_STYLES
        for kind, (label, col, size) in styles.items():
            sub = st[st["type"] == kind]
            if sub.empty:
                continue
            fig.add_trace(go.Scattermap(lon=sub.geometry.x, lat=sub.geometry.y, mode="markers", name=label,
                                        text=sub["name"], hovertemplate="%{text}<extra>" + label + "</extra>",
                                        marker=dict(size=size, color=col)))
    if draw:  # one faint point per cell, so a lasso or box on the map selects cells for a green corridor
        rr, cc = np.nonzero(grid.mask)
        lon, lat = to_ll.transform(grid.x0 + (cc + 0.5) * grid.cell, grid.y0 - (rr + 0.5) * grid.cell)
        fig.add_trace(go.Scattermap(lon=lon, lat=lat, mode="markers", name="Cells (select for corridor)",
                                    customdata=rr * nc + cc, hoverinfo="skip", showlegend=False,
                                    marker=dict(size=7, color="#1F6B52", opacity=0.05),
                                    selected=dict(marker=dict(opacity=0.9, color="#B5541C")),
                                    unselected=dict(marker=dict(opacity=0.05))))
    cfg = fig.layout.map.to_plotly_json()
    layers = list(cfg.get("layers", []))
    layers.append(dict(sourcetype="image", source=uri, coordinates=corners, below="traces", opacity=opacity))
    # Fit the study area to the full-width map frame (about 1000 x 640 px).
    lons, lats = [c[0] for c in corners], [c[1] for c in corners]
    dlon = max(max(lons) - min(lons), 1e-4)
    mid = np.radians((max(lats) + min(lats)) / 2)
    dlat = max(max(lats) - min(lats), 1e-4) / np.cos(mid)
    zoom = float(np.log2(min(1000 * 360 / (512 * dlon), 600 * 360 / (512 * dlat)))) - 0.1
    fig.update_layout(map=dict(layers=layers, zoom=zoom,
                               center=dict(lon=(max(lons) + min(lons)) / 2, lat=(max(lats) + min(lats)) / 2)),
                      height=640, showlegend=False)  # the legend sits under the map (legend_html)
    return fig
