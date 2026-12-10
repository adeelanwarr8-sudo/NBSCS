"""NBS-CarbonSim: Streamlit user interface.

Run with:  streamlit run app.py

The interface is complete. Carbon (carbon.py), transport (transport.py, a calibrated proxy) and farmland
results use cited values; air-temperature and nutrient results are still illustrative placeholders
(see kpis.py) until InVEST and the surrogate are built.
"""

import json
import time
from dataclasses import asdict, replace
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shapely
import streamlit as st

import aoi
import engine_client
import exports
import surrogate

from grid import COLS, ROWS, build_kristianstad, load_real_grid
from kpis import Accounting, compute_kpis, fmt, out_of_range
from optimiser import search
from scenarios import DEMAND_DEFAULT, DEMAND_MAX, Levers, apply_levers
from ui import (CSS, real_grid_map, map_features, study_area_map, compare_table_html, kpi_cards, legend_html, map_figure, notes_html, scenario_cards_html,
                selected_panel_html)

st.set_page_config(page_title="NBS-CarbonSim", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")
# Theme fallback for when config.toml is not in .streamlit/ (see README). Streamlit sends the theme
# when a session starts, so after setting it the first run reruns once to pick it up.
_THEME = {"theme.primaryColor": "#1F6B52", "theme.backgroundColor": "#F4F5F2",
          "theme.secondaryBackgroundColor": "#FFFFFF", "theme.textColor": "#16211C"}
_changed = False
for _opt, _val in _THEME.items():
    try:
        if st.get_option(_opt) is None:
            st._config.set_option(_opt, _val)
            _changed = True
    except Exception:
        pass
if _changed and not st.session_state.get("_theme_rerun"):
    st.session_state["_theme_rerun"] = True
    st.rerun()
st.markdown(CSS, unsafe_allow_html=True)

LEVER_KEYS = ["demand", "infill", "restrict", "canopy", "roofs", "wetland_ha"]
PRESETS = {
    "Baseline": None,
    "Infill-led": Levers(infill=90, restrict=80, canopy=5, roofs=0, wetland_ha=0),
    "Green corridor": Levers(infill=20, restrict=0, canopy=30, roofs=40, wetland_ha=120),
}
MAX_SLOTS = 4


@st.cache_resource
def get_preset(name: str):
    return aoi.preset(name)


# Municipality-wide grids built by build_grid.py, and the infill radius around the centre (cells), used only
# when a grid has no station data (with stations the radius is 1 km from a station, grid.STATION_RADIUS_CELLS).
REAL_GRIDS = {"Kristianstad": (aoi.HERE / "grid_kristianstad.parquet", 12),
              "Stockholm": (aoi.HERE / "grid_stockholm.parquet", 60)}
STATION_FILES = {"Kristianstad": aoi.HERE / "stations_kristianstad.geojson",
                 "Stockholm": aoi.HERE / "stations_stockholm.geojson"}


@st.cache_resource
def stations_for(municipality: str, area_wkb: bytes):
    """Stations inside the study area, or None when there is no station file."""
    import geopandas as gpd
    import shapely
    path = STATION_FILES.get(municipality)
    if path is None or not path.exists():
        return None
    st_ = gpd.read_file(path).to_crs(3006)
    return st_[st_.within(shapely.from_wkb(area_wkb).buffer(1))]


@st.cache_resource
def real_grid(municipality: str, area_wkb: bytes):
    import shapely
    path, radius = REAL_GRIDS[municipality]
    return load_real_grid(path, shapely.from_wkb(area_wkb), radius)


@st.cache_resource
def demo_grid():
    return build_kristianstad()


def grid_for(study):
    """The real NMD grid where it exists for the municipality, otherwise the synthetic demo grid."""
    path, _ = REAL_GRIDS.get(study.municipality, (None, None))
    if path is not None and path.exists():
        return real_grid(study.municipality, study.geometry.wkb)
    return demo_grid()


def init_state():
    defaults = Levers()
    for k in LEVER_KEYS:
        st.session_state.setdefault(k, getattr(defaults, k))
    # Preset scenarios leave out the number of residents, so they always use the current figure.
    st.session_state.setdefault("saved", [{"name": n, "levers": ({k: v for k, v in asdict(lv).items() if k != "demand"}
                                                                if lv else None)} for n, lv in PRESETS.items()])
    st.session_state.setdefault("opt_df", None)
    st.session_state.setdefault("period", 20)
    st.session_state.setdefault("gwp", "AR5")
    st.session_state.setdefault("ev_share", 60)


def load_settings_file():
    """Restore levers and accounting from an exported settings file, or saved scenarios from a scenarios file."""
    f = st.session_state.get("settings_upload")
    if f is None:
        return
    try:
        d = json.loads(f.getvalue().decode("utf-8"))
        if isinstance(d, dict) and "saved" in d:
            st.session_state["saved"] = [{"name": s["name"], "levers": s["levers"]} for s in d["saved"]][:MAX_SLOTS]
            st.session_state["load_msg"] = ("success", f"Loaded {len(st.session_state['saved'])} saved scenarios.")
            return
        levers, accd = exports.parse_settings(f.getvalue())
        for k, v in levers.items():
            st.session_state[k] = v
        for k, key in (("period_years", "period"), ("gwp", "gwp"), ("ev_share", "ev_share")):
            if k in accd:
                st.session_state[key] = accd[k]
        st.session_state["load_msg"] = ("success", "Scenario settings loaded.")
    except Exception as exc:  # malformed file
        st.session_state["load_msg"] = ("error", f"Could not read the file: {exc}")


def current_levers() -> Levers:
    return Levers(**{k: int(st.session_state[k]) for k in LEVER_KEYS},
                  corridor=tuple(st.session_state.get("corridor", [])))


def evaluate(grid, lv: Levers | None, acc: Accounting):
    """KPIs for a saved scenario. None means the baseline: no change."""
    if lv is None:
        lv = Levers(infill=0, restrict=100, canopy=0, roofs=0, wetland_ha=0, demand=0)
    sc = apply_levers(grid, lv)
    return sc, compute_kpis(grid, sc, lv, acc)


init_state()

# ---------------- sidebar: controls ----------------
with st.sidebar:
    st.markdown("### Study area")
    area_choice = st.radio("Study area", ["Stockholm", "Kristianstad", "Custom area"], index=0, horizontal=True,
                           format_func=lambda s: "Stockholm municipality" if s == "Stockholm" else s,
                           label_visibility="collapsed")
    if area_choice == "Custom area":
        st.caption(f"Must lie within Stockholm or Kristianstad municipality; {aoi.MIN_KM2:g}–"
                   f"{aoi.MAX_KM2[aoi.deployment()]:g} km².")
        upload = st.file_uploader("Upload an area (GeoJSON, GeoPackage or zipped shapefile)",
                                  type=["geojson", "json", "gpkg", "zip"])
        study = None
        if upload is not None:
            try:
                study = aoi.validate_custom(aoi.read_upload(upload.name, upload.getvalue()))
            except Exception as exc:  # unreadable file
                study = aoi.AoiResult(ok=False, messages=[("error", f"Could not read the file: {exc}")])
            for level, text in study.messages:
                getattr(st, level)(text)
        if study is None or not study.ok:
            study = aoi.preset("Kristianstad")
            st.caption("Showing the Kristianstad preset until a valid area is uploaded.")
    else:
        study = get_preset(area_choice)
    st.caption(f"{study.municipality} · {study.area_km2:,.0f} km² · about {study.cells:,} cells")
    _city = study.municipality if study.municipality in DEMAND_MAX else "Kristianstad"
    if st.session_state.get("demand_city") != _city:  # a new municipality starts from its planning figure
        st.session_state["demand"] = DEMAND_DEFAULT[_city]
        st.session_state["demand_city"] = _city
    st.session_state["demand"] = min(int(st.session_state["demand"]), DEMAND_MAX[_city])
    # Levers sit in a form: moving them changes nothing until Run analysis is pressed.
    st.markdown('<div class="run-hint">Set the levers, then press <b>Run analysis</b> to update the map and '
                'results.</div>', unsafe_allow_html=True)
    with st.form("levers_form", border=False, enter_to_submit=False):
        st.number_input("New residents to house by 2040", min_value=0, max_value=DEMAND_MAX[_city],
                        step=1000 if _city == "Stockholm" else 500, key="demand",
                        help=f"Up to {DEMAND_MAX[_city]:,} in {_city}. Starts at {DEMAND_DEFAULT[_city]:,}, about the "
                             "growth the municipality plans for by 2040.")

        st.markdown("### Growth levers")
        st.slider("Infill share of new housing (%)", 0, 100, step=5, key="infill",
                  help="Share of the new residents housed by densifying low-density homes within 1 km of a rail, "
                       "metro, tram or bus station, nearest the station first. The rest goes to the town edge.")
        st.slider("Edge-growth restriction (%)", 0, 100, step=5, key="restrict",
                  help="Caps new building on farmland at the town edge.")

        st.markdown("### Nature-based solutions")
        st.slider("Tree canopy increase (%)", 0, 40, step=5, key="canopy")
        st.slider("Green roofs (% of eligible roofs)", 0, 60, step=5, key="roofs")
        st.slider("Wetland restoration (ha)", 0, 150, step=10, key="wetland_ha",
                  help="Farmland closest to existing water and wetland first.")
        n_corr = len(st.session_state.get("corridor", []))
        st.caption(f"Green corridor: {n_corr} cells drawn" if n_corr else
                   "Green corridor: switch on *Draw a green corridor* above the map and lasso cells.")

        st.markdown("### Accounting")
        period = st.selectbox("Accounting period", [20, 30, 50], format_func=lambda y: f"{y} years", key="period")
        gwp = st.selectbox("GWP set", ["AR5", "AR6"], format_func=lambda g: f"IPCC {g}", key="gwp")
        ev = st.slider("Electric car share, 2040 (%)", 0, 100, step=10, key="ev_share",
                       help="Share of car kilometres driven electrically. Today about 19% of cars registered in "
                            "Stockholm municipality and 5% in Kristianstad are electric (Kolada, 2024).")
        st.form_submit_button("Run analysis", type="primary", width="stretch", icon=":material/play_arrow:", key="run_analysis",
                              help="Updates the map and all results with the levers above.")
    period, gwp, ev = st.session_state["period"], st.session_state["gwp"], st.session_state["ev_share"]
    acc = Accounting(period_years=period, gwp=gwp, ev_share=ev)

    st.markdown("### Scenarios")
    st.file_uploader("Load settings or saved scenarios (JSON)", type=["json"], key="settings_upload",
                     on_change=load_settings_file)
    if st.session_state.get("load_msg"):
        level, text = st.session_state.pop("load_msg")
        getattr(st, level)(text)
    saved = st.session_state["saved"]
    st.caption(f"{len(saved)} of {MAX_SLOTS} slots used: " + ", ".join(s["name"] for s in saved))
    full = len(saved) >= MAX_SLOTS
    new_name = st.text_input("Scenario name", value=f"Scenario {len(saved) + 1}", disabled=full)
    if st.button("All 4 slots used" if full else "Save as scenario", disabled=full, width="stretch",
                 icon=":material/bookmark_add:"):
        saved.append({"name": new_name.strip() or f"Scenario {len(saved) + 1}", "levers": asdict(current_levers())})
        st.rerun()

grid = grid_for(study)
_corr_key = (study.municipality, round(study.area_km2, 3))
if st.session_state.get("corridor_area") != _corr_key:  # drawn cells belong to one study area's grid
    st.session_state["corridor"] = []
    st.session_state["corridor_area"] = _corr_key
lv = current_levers()
sc = apply_levers(grid, lv)
kpis = compute_kpis(grid, sc, lv, acc)

def full_engine_panel(grid, study, lv, custom: bool):
    """Run InVEST itself on the current scenario through the GitHub Actions runner (engine_client.py)."""
    if not grid.real:
        return
    cfg = engine_client.config(st.secrets)
    settings = {"place": grid.place, "levers": asdict(lv),
                "area": shapely.geometry.mapping(study.geometry) if custom and study.geometry is not None else None}
    key = json.dumps(settings, sort_keys=True, default=str)
    jobs = st.session_state.setdefault("engine_jobs", {})
    job = jobs.get(key)
    with st.container():
        if cfg is None:
            st.caption("Not connected: add a GitHub token to the app's secrets (see engine_client.py).")
            st.button("Verify results", disabled=True, width="stretch")
            return
        if job is None:
            if st.button("Verify results (about 5 min)", type="primary", width="stretch"):
                try:
                    jobs[key] = {"job_id": engine_client.dispatch(cfg, settings), "result": None,
                                 "started": time.time()}
                    st.rerun()
                except Exception as exc:  # network or permission error
                    st.error(f"Could not start the run: {exc}")
            return
        if job["result"] is None:
            s = engine_client.status(cfg, job["job_id"])
            if s["state"] == "completed" and s["conclusion"] == "success":
                job["result"] = engine_client.result(cfg, s["run_id"])
            elif s["state"] == "completed":
                st.error(f"The check failed ({s['conclusion']}). [Open the run]({s['url']})")
                if st.button("Try again", width="stretch"):
                    jobs.pop(key)
                    st.rerun()
                return
            elif s["state"] == "not_found":
                # GitHub lists a dispatched run only after a short delay, so a missing run is normal at first.
                waited = time.time() - job.get("started", 0)
                if waited < 180:
                    st.info("Starting the check. It can take up to a minute to begin; press Check again shortly.")
                    st.button("Check again", width="stretch")
                else:
                    st.error("The check did not start. Try again, or look at the Actions page of the GitHub repository.")
                    if st.button("Start again", width="stretch"):
                        jobs.pop(key)
                        st.rerun()
                return
            else:
                st.info(f"Check {s['state'].replace('_', ' ')}; it takes about 5 minutes. "
                        + (f"[Follow progress]({s['url']})" if s["url"] else ""))
                st.button("Check again", width="stretch")
                return
        r = job["result"]
        rows = [("Hot-day air temperature, °C where residents live", r["cool_c"], r["surrogate"]["cool_c"], 3),
                ("N export, kg per year", r["n_exp_kg"], r["surrogate"]["n_exp_kg"], 0),
                ("P export, kg per year", r["p_exp_kg"], r["surrogate"]["p_exp_kg"], 1)]
        if "hot_residents" in r:
            rows.insert(1, ("Residents in hottest 10% of cells", r["hot_residents"], None, 0))
        diffs = [abs(b - a) / abs(a) for _, a, b, _ in rows if b is not None and abs(a) > 1e-12]
        worst = 100 * max(diffs) if diffs else 0.0
        if worst <= 15:
            st.success(f"**Verified.** The detailed model confirms the heat and water results for this scenario: "
                       f"all within {max(worst, 1):.0f}%.")
        else:
            st.warning(f"**Check the heat and water results.** For this scenario the detailed model differs from "
                       f"the cards by up to {worst:.0f}%; treat those cards as indicative.")


# ---------------- header ----------------
INTRO_HTML = """
<div class="intro">
  <p class="intro-lead">A web map for planners: compare ways of housing a growing population and adding nature-based
  solutions, and see what each choice does to the climate and the landscape.</p>
  <div class="intro-grid">
    <div class="intro-card">
      <div class="sec-label">How it works</div>
      <ol>
        <li><b>Pick a study area:</b> Stockholm, central Kristianstad, or your own area within either municipality.</li>
        <li><b>Set the levers</b> in the sidebar: new residents and the infill / town-edge split, tree canopy,
        green roofs, and farmland restored to wetland.</li>
        <li><b>See the results at once</b> on a 100 m map and eight result cards, each with a range.</li>
        <li><b>Save and compare</b> scenarios, or let the optimiser find the best trade-offs.</li>
      </ol>
    </div>
    <div class="intro-card">
      <div class="sec-label">What it measures</div>
      <ul class="measure-list">
        <li><span class="dot" style="background:#1F6B52"></span><b>Carbon</b> stored in trees and soil, and the yearly
        flux, incl. drained peat and wetland methane</li>
        <li><span class="dot" style="background:#5B6CB0"></span><b>Transport</b> emissions avoided by living centrally</li>
        <li><span class="dot" style="background:#B5541C"></span><b>Heat</b> on a hot day, and who lives in the hottest
        places</li>
        <li><span class="dot" style="background:#3F86B8"></span><b>Water:</b> nitrogen and phosphorus reaching streams</li>
        <li><span class="dot" style="background:#C9A227"></span><b>Farmland</b> lost, weighted by quality, and greenfield
        land taken</li>
      </ul>
    </div>
  </div>
</div>
"""

with st.container(key="hero"):
    head_l, head_r = st.columns([5, 1], vertical_alignment="center")
    head_l.markdown('<div class="hero-kicker">Spatial decision support · Nature-based solutions</div>'
                    '<div class="app-bar"><span class="app-title">NBS-CarbonSim</span>'
                    '</div>'
                    '<div class="hero-sub">Housing growth, nature-based solutions and their climate and landscape '
                    'effects · Stockholm and Kristianstad</div>', unsafe_allow_html=True)
with head_r:
    with st.popover("Export", width="stretch"):
        settings = exports.settings_dict(study.municipality, study.area_km2, area_choice == "Custom area", lv, acc)
        st.download_button("Scenario settings (JSON)", json.dumps(settings, indent=2), "nbs_carbonsim_scenario.json",
                           "application/json", width="stretch")
        st.download_button("Saved scenarios (JSON)",
                           json.dumps({"saved": st.session_state["saved"], "exported": date.today().isoformat()}, indent=2),
                           "nbs_carbonsim_saved_scenarios.json", "application/json", width="stretch")
        kpi_df = pd.DataFrame([{"result": k.title, "central": k.central, "low": k.low, "high": k.high,
                                "unit": k.unit, "module": k.module, "method": k.method} for k in kpis])
        st.download_button("Results table (CSV)", kpi_df.to_csv(index=False), "nbs_carbonsim_results.csv",
                           "text/csv", width="stretch")
        exp_key = (study.municipality, round(study.area_km2, 3), tuple(asdict(lv).values()), tuple(asdict(acc).values()))
        if grid.real:
            if st.session_state.get("gpkg_key") != exp_key:
                if st.button("Prepare scenario map (GeoPackage)", width="stretch"):
                    st.session_state["gpkg"] = exports.geopackage(grid, sc, lv)
                    st.session_state["gpkg_key"] = exp_key
                    st.rerun()
            else:
                st.download_button("Scenario map (GeoPackage)", st.session_state["gpkg"], "nbs_carbonsim_scenario.gpkg",
                                   "application/geopackage+sqlite3", width="stretch")
        if st.session_state.get("pdf_key") != exp_key:
            if st.button("Prepare two-page summary (PDF)", width="stretch"):
                st.session_state["pdf"] = exports.summary_pdf(grid, sc, lv, kpis, settings, study.municipality)
                st.session_state["pdf_key"] = exp_key
                st.rerun()
        else:
            st.download_button("Two-page summary (PDF)", st.session_state["pdf"], "nbs_carbonsim_summary.pdf",
                               "application/pdf", width="stretch")

with st.expander("About this tool", expanded=True):
    st.markdown(INTRO_HTML, unsafe_allow_html=True)

tab_map, tab_cmp, tab_opt, tab_method = st.tabs(["Map and impacts", "Compare", "Optimise", "Data sources"])

SURVEY_TYPES = {2: "field survey 1:25 000 (±25 m)", 3: "image interpretation 1:50 000 (±50–100 m)",
                4: "field survey 1:50 000 (±50–75 m)", 5: "image interpretation 1:100 000 (±100–200 m)"}


def soil_survey_text(g) -> str:
    """Share of the study area's land cells by SGU survey method, e.g. for the Data sources tab."""
    if g.soil_maptype is None:
        return "1:25 000–1:100 000 maps, aggregated to 100 m"
    land = g.mask & (g.soil_maptype > 0)
    vals, counts = np.unique(g.soil_maptype[land], return_counts=True)
    parts = [f"{c / counts.sum():.0%} {SURVEY_TYPES.get(int(v), f'type {v}')}"
             for v, c in sorted(zip(vals, counts), key=lambda t: -t[1])]
    return "; ".join(parts) + "; aggregated to 100 m"


# ---------------- tab 1: map and impacts ----------------
with tab_map:
    if grid.real:
        with st.container(key="map_toolbar"):
            c1, c2, c3, c4, c5 = st.columns([1.3, 1.25, 1.15, 1.6, 0.9], gap="medium", vertical_alignment="center")
            farm_layer = "Farmland (field blocks)" if grid.farm is not None else "Farmland quality"
            layers = ["Land cover", "Residents", "Soil type", "Heat mitigation (HMI)", "Nutrient retention", farm_layer]
            if grid.farm is not None and grid.quality is not None:
                layers.append("Farmland quality")
            if grid.soil is None:
                layers.remove("Soil type")
            if grid.pop is None:
                layers.remove("Residents")
            if grid.lst is not None:
                layers.insert(2, "Surface temperature (summer)")
            if surrogate.bundle(grid) is not None:  # InVEST surrogates replace the illustrative index layers
                layers[layers.index("Heat mitigation (HMI)")] = "Air temperature, hot day"
                layers[layers.index("Nutrient retention")] = "Nitrogen export"
            layer = c1.selectbox("Layer", layers)
            basemap = c2.radio("Basemap", ["Map", "Satellite"], index=1, horizontal=True, key="basemap")
            outline = c3.checkbox("Outline changed cells", value=True)
            show_st = c3.checkbox("Show stations", value=grid.stations, disabled=not grid.stations)
            swipe = c4.slider("Swipe: baseline left, scenario right", 0, 100, 50, step=2)
            opacity = c5.slider("Grid opacity", 0.2, 1.0, 0.8, step=0.1)
        with st.container(key="map_card"):
            t1, t2 = st.columns([3, 1], vertical_alignment="bottom")
            t1.markdown(f'<div class="sec-label">Map</div><div class="card-title">{study.municipality} · {layer.lower()}</div>',
                        unsafe_allow_html=True)
            draw = t2.toggle("Draw a green corridor", key="draw_mode",
                             help="Use the lasso or box tool at the top right of the map to select cells; "
                                  "they become tree canopy (water and wetland cells are skipped).")
            st.caption(f"{int(grid.mask.sum()):,} cells of 100 m · "
                       f"{int(sc.changed.sum())} cells changed in this scenario")
            fig_map = real_grid_map(grid, sc, layer, swipe, outline, lv.roofs, basemap, study,
                                    aoi.municipality(study.municipality), opacity,
                                    stations_for(study.municipality, study.geometry.wkb) if show_st else None,
                                    draw=draw)
            if draw:
                fig_map.update_layout(dragmode="lasso")
                ev_map = st.plotly_chart(fig_map, width="stretch", key="map_draw", on_select="rerun",
                                         selection_mode=("lasso", "box"),
                                         config={"displayModeBar": True, "scrollZoom": True,
                                                 "modeBarButtonsToRemove": ["toImage"]})
                pts = (ev_map or {}).get("selection", {}).get("points", []) if ev_map else []
                picked = [int(p["customdata"]) for p in pts if "customdata" in p]
                d1, d2 = st.columns(2)
                if d1.button(f"Add {len(picked)} cells as corridor", disabled=not picked, width="stretch"):
                    st.session_state["corridor"] = sorted(set(st.session_state.get("corridor", [])) | set(picked))
                    st.rerun()
                if d2.button("Clear corridor", disabled=not st.session_state.get("corridor"), width="stretch"):
                    st.session_state["corridor"] = []
                    st.rerun()
            else:
                st.plotly_chart(fig_map, width="stretch", config={"displayModeBar": False, "scrollZoom": True})
            _stations = stations_for(study.municipality, study.geometry.wkb) if show_st else None
            st.markdown(legend_html(layer, map_features(study.municipality, basemap, _stations)), unsafe_allow_html=True)
        credit = "Imagery: Esri World Imagery" if basemap == "Satellite" else "Basemap © OpenStreetMap contributors"
        soil_credit = " Soil: SGU soil-type map (CC0)." if grid.soil is not None else ""
        if grid.farm is not None:
            soil_credit += " Farmland: Jordbruksverket field blocks."
        if grid.pop is not None:
            soil_credit += " Population: SCB statistik på rutor 2025."
        if grid.stations:
            soil_credit += " Stations: © OpenStreetMap contributors (ODbL)."
        if grid.lst is not None:
            soil_credit += " Surface temperature: Landsat 8–9, USGS/NASA."
        if grid.fq_weight is not None:
            soil_credit += " Farmland soils: DSMS 2025, SLU (CC-BY 4.0; Piikki & Söderström 2019)."
        st.caption(f"{credit}. Land cover: NMD2023 v2.1, Naturvårdsverket (CC0).{soil_credit} "
                   "Boundaries: Kommungränser Sverige, SCB urban areas, Naturvårdsverket.")
        if layer == "Surface temperature (summer)":
            st.caption("Median land surface temperature on clear June–August days, 2022–2026, Landsat 8 and 9 "
                       "around midday. In the scenario, changed cells take the study area's average for their new "
                       "land cover, and green roofs cool dense and industrial cells.")
        if layer == "Farmland quality" and grid.fq_weight is not None:
            st.caption("Soil-based indicator from SLU's digital soil map of arable land (DSMS 2025): High = loams and "
                       "medium clays; Medium = sandy loams and other clays; Lower = sands, loamy sands, very heavy clays "
                       "and organic soils. Not the official arable-land classification. Pixel values are uncertain; "
                       "averages over many cells are more reliable.")
        if layer == "Residents":
            st.caption(f"{grid.pop['pop_total'][grid.mask].sum():,.0f} residents in the study area (SCB, "
                       "31 December 2025), spread from 1 km squares to 100 m cells by building share. "
                       "In the scenario, new homes add residents to the cells built on.")
        if layer == "Farmland (field blocks)":
            st.caption("Jordbruksverket field blocks, 2025. In the scenario, farmland built on or turned into "
                       "wetland is shown as no longer farmland. Quality classes are not yet loaded.")
        if layer == "Soil type":
            st.caption("The soil map is the same in baseline and scenario; outlined cells show where the scenario "
                       "builds or restores on each soil. New wetlands go on peat, gyttja, clay, silt or alluvium first.")
    else:
        with st.expander(f"Study area · {study.municipality} · {study.area_km2:,.0f} km²", expanded=True):
            basemap = st.radio("Basemap", ["Map", "Satellite"], index=1, horizontal=True, key="basemap")
            st.plotly_chart(study_area_map(study, aoi.municipality(study.municipality), basemap), width="stretch",
                            config={"displayModeBar": False, "scrollZoom": True})
            credit = ("Imagery: Esri World Imagery" if basemap == "Satellite" else "Basemap © OpenStreetMap contributors")
            st.caption(f"{credit}. Municipal boundaries: Kommungränser Sverige. NMD land cover for {study.municipality} is not loaded "
                       "yet, so the analysis grid below is synthetic demo data.")
        with st.container(key="map_toolbar"):
            c1, c2, c3 = st.columns([1.3, 1, 2], gap="medium", vertical_alignment="center")
            layer = c1.selectbox("Layer", ["Land cover", "Heat mitigation (HMI)", "Nutrient retention", "Farmland quality"])
            outline = c2.checkbox("Outline changed cells", value=True)
            swipe = c3.slider("Swipe: baseline left, scenario right", 0, 100, 50, step=2)
        with st.container(key="map_card"):
            st.markdown(f'<div class="sec-label">Map</div><div class="card-title">Demo grid · {layer.lower()}</div>',
                        unsafe_allow_html=True)
            st.caption(f"100 m grid ({COLS} × {ROWS} cells, synthetic) · {int(sc.changed.sum())} cells changed in this scenario")
            st.plotly_chart(map_figure(grid, sc, layer, swipe, outline, lv.roofs), width="stretch",
                            config={"displayModeBar": False})
            st.markdown(legend_html(layer), unsafe_allow_html=True)

    # Impacts under the map, then the verification check under the cards.
    st.markdown('<div class="section-head"><div><div class="sec-label">Results</div>'
                '<div class="card-title">Impacts vs. baseline</div></div>'
                '<div class="card-sub">Central value, with low to high range</div></div>', unsafe_allow_html=True)
    oor = out_of_range(lv, grid)
    if oor:
        st.warning("**Outside the surrogate's training range:** " + ", ".join(oor) +
                   ". Emulated results may be unreliable; verify them below.")
    if sc.unmet_residents > 0:
        st.error(f"**{sc.unmet_residents:,} residents not housed.** Raise infill or relax the edge "
                 f"restriction to meet the {lv.demand:,} target.")
    st.markdown(kpi_cards(kpis), unsafe_allow_html=True)
    st.markdown('<p class="small-note">Green numbers are better than today, orange worse. Emulated: fast estimate trained on '
                'runs of a detailed model, shown with its test error. Land conversions are counted once, in carbon.</p>',
                unsafe_allow_html=True)
    if grid.real:
        st.markdown('<div class="section-head"><div><div class="sec-label">Check</div>'
                    '<div class="card-title">Verify these results</div></div>'
                    '<div class="card-sub">Reruns the heat and water results with the detailed model for this scenario</div></div>',
                    unsafe_allow_html=True)
        with st.container(key="engine_card"):
            full_engine_panel(grid, study, lv, area_choice == "Custom area")

# ---------------- tab 2: compare ----------------
SHORT = {"flux": "carbon flux", "stock": "carbon stock", "avoided": "avoided car travel", "cool": "cooling",
         "hot": "heat relief", "nexp": "nutrient retention", "qloss": "farmland protection", "take": "land take"}


def lever_summary(d: dict | None) -> str:
    if not d:
        return "Current land cover. No new interventions."
    return (f"Infill {d['infill']}%, edge restriction {d['restrict']}%, canopy +{d['canopy']}%, "
            f"green roofs {d['roofs']}%, wetlands {d['wetland_ha']} ha.")


with tab_cmp:
    saved_list = st.session_state["saved"]
    results = []
    for s in saved_list:
        lvs = Levers(**{"demand": int(st.session_state["demand"]), **s["levers"]}) if s["levers"] else None
        s_sc, s_k = evaluate(grid, lvs, acc)
        results.append((s, s_sc, s_k))
    names = [s["name"] for s, _, _ in results]

    st.markdown(f"### Compare scenarios · {study.municipality}")
    st.caption(f"All {len(results)} scenarios aim to house {lv.demand:,} new residents by 2040 "
               "(any shortfall shows under Residents not housed). The Baseline column shows today's level; the other "
               "columns show the change from it. Green is better than today, orange worse.")
    st.markdown(scenario_cards_html([(s["name"], lever_summary(s["levers"])) for s, _, _ in results]),
                unsafe_allow_html=True)

    table_rows = []
    for idx, k0 in enumerate(results[0][2]):
        vals = [s_k[idx].central for _, _, s_k in results]
        title = {"nexp": "Nitrogen export to receiving waters"}.get(k0.key, k0.title)
        unit = "weighted ha" if k0.key == "qloss" else k0.unit  # the card's unit also counts the baseline's hectares
        table_rows.append((title, unit, vals, k0.lower_is_better, k0.decimals, k0.today))
        if k0.key == "nexp":
            table_rows.append(("Phosphorus export", "kg P per year",
                               [next(k for k in s_k if k.key == "nexp").extra or 0.0 for _, _, s_k in results], True, 1,
                               k0.today_extra))
    table_rows.append(("Residents not housed", "persons", [float(s_sc.unmet_residents) for _, s_sc, _ in results],
                       True, 0, "none"))
    base_cols = [i for i, (s, _, _) in enumerate(results) if not s["levers"]]
    st.markdown(compare_table_html(names, table_rows, base_cols), unsafe_allow_html=True)

    # Plain-language trade-offs: what each scenario leads and trails on, among the non-baseline scenarios.
    scen = [(s["name"], {k.key: (k.central, k.lower_is_better) for k in s_k}) for s, _, s_k in results if s["levers"]]
    notes = []
    if len(scen) >= 2:
        for name, vals in scen:
            gaps = {}
            for key in SHORT:
                col = [v[key][0] if not v[key][1] else -v[key][0] for _, v in scen]  # higher = better
                lo, hi = min(col), max(col)
                mine = vals[key][0] if not vals[key][1] else -vals[key][0]
                gaps[key] = (mine - lo) / (hi - lo) if hi > lo else 0.5
            best = max(gaps, key=gaps.get)
            worst = min(gaps, key=gaps.get)
            notes.append((f"{name}: best on {SHORT[best]}, weakest on {SHORT[worst]}",
                          f"Among the compared scenarios, {name} does best on {SHORT[best]} "
                          f"({fmt(vals[best][0])}) and least well on {SHORT[worst]} ({fmt(vals[worst][0])})."))
        st.markdown(notes_html(notes), unsafe_allow_html=True)
    else:
        st.info("Save at least two scenarios to see their trade-offs.")

    removable = [s["name"] for s in saved_list if s["levers"]]
    if removable:
        with st.expander("Manage scenarios"):
            rc1, rc2, _ = st.columns([2, 1, 2], vertical_alignment="bottom")
            to_remove = rc1.selectbox("Remove a scenario", removable)
            if rc2.button("Remove", width="stretch", icon=":material/delete:"):
                st.session_state["saved"] = [s for s in saved_list if s["name"] != to_remove]
                st.rerun()

# ---------------- tab 3: optimise ----------------
WEIGHT_KEYS = {"carbon": ("w_carbon", "Carbon", 40), "heat": ("w_heat", "Heat relief", 35),
               "nutrient": ("w_nutrient", "Nutrient retention", 15), "farmland": ("w_farmland", "Farmland protected", 10)}
st.session_state.setdefault("opt_budget", 150)
for _k, (_key, _lbl, _dflt) in WEIGHT_KEYS.items():
    st.session_state.setdefault(_key, _dflt)
st.session_state.setdefault("opt_ver", 0)


def run_optimiser():
    weights = {k: st.session_state[key] for k, (key, _, _) in WEIGHT_KEYS.items()}
    base = current_levers()
    df = search(grid, base, acc, int(st.session_state["opt_budget"]), weights)
    # Reference: the housing as set in the sidebar, with no nature-based solutions. The chart shows each
    # placement's gain over it, so "better" always points up and to the right.
    from optimiser import evaluate as _opt_eval, load_costs, roof_ha_per_pct
    ref = _opt_eval(grid, replace(base, canopy=0, roofs=0, wetland_ha=0), acc, load_costs(), roof_ha_per_pct(grid))
    if len(df):
        df["carbon_gain"] = df["carbon"] - ref["carbon"]
        df["heat_gain"] = df["heat"] - ref["heat"]
    st.session_state["opt_ref"] = ref
    st.session_state["opt_df"] = df
    front = df[df["pareto"]].reset_index(drop=True)
    st.session_state["opt_sel"] = int(front["score"].idxmax()) if len(front) else 0
    st.session_state["opt_ver"] += 1  # new chart key clears the old click selection


_opt_key = (study.municipality, round(study.area_km2, 3), grid.real)
if st.session_state.get("opt_key") != _opt_key:  # results belong to one study area; run on request (about 30 s)
    st.session_state["opt_df"] = None
    st.session_state["opt_key"] = _opt_key

with tab_opt:
    o_left, o_mid, o_right = st.columns([0.85, 2.35, 1.3], gap="medium")

    with o_left, st.container(key="opt_left"):
        st.markdown('<div class="sec-label">Budget</div>', unsafe_allow_html=True)
        st.number_input("Land for NBS (ha)", 20, 400, step=10, key="opt_budget")
        st.markdown('<div class="sec-label">Objective weights</div>', unsafe_allow_html=True)
        for _k, (key, lbl, _) in WEIGHT_KEYS.items():
            st.slider(lbl, 0, 100, key=key)
        if st.button("Run optimiser", type="primary", width="stretch"):
            with st.spinner("Running NSGA-II…"):
                run_optimiser()
            st.rerun()
        st.caption("NSGA-II (40 candidates × 6 generations) on the same engine as the map, with the same fast "
                   "estimates for heat and nutrients.")

    df = st.session_state["opt_df"]
    if df is not None and len(df) and "carbon_gain" not in df:  # results from an earlier version of the app
        df = st.session_state["opt_df"] = None
    front = df[df["pareto"]].reset_index(drop=True) if df is not None else None
    chart_key = f"pareto_{st.session_state['opt_ver']}"

    # A click on a Pareto-optimal dot (trace 1) selects it.
    ev = st.session_state.get(chart_key)
    try:
        pts = ev["selection"]["points"] if ev else []
    except (KeyError, TypeError):
        pts = []
    if pts and pts[0].get("curve_number") == 1:
        st.session_state["opt_sel"] = int(pts[0]["point_index"])

    if front is None:
        with o_mid, st.container(key="opt_mid"):
            st.info("Set the land budget and weights, then press **Run optimiser** "
                    "(about 30 seconds).")
    elif front.empty:
        with o_mid, st.container(key="opt_mid"):
            st.info("No feasible placement within this budget. Raise the land budget and run again.")
    else:
        sel_i = min(st.session_state.get("opt_sel", 0), len(front) - 1)
        sel = front.iloc[sel_i]

        with o_mid, st.container(key="opt_mid"):
            st.markdown('<div class="sec-label">Trade-off</div><div class="card-title">Carbon vs. heat relief</div>'
                        '<p class="card-sub">Each dot is one way to place trees, green roofs and wetlands within the '
                        'land budget. Up and to the right is better; the shaded corner beats growth alone on both. '
                        'The green line links the best trade-offs; '
                        'click a green dot to inspect it.</p>', unsafe_allow_html=True)
            dom_all = df[~df["pareto"]]
            dom = dom_all.sample(n=min(40, len(dom_all)), random_state=1)
            keep = dict(marker=dict(opacity=1))
            fig = go.Figure()
            gx, gy = "carbon_gain", "heat_gain"
            xs = pd.concat([df[gx], pd.Series([0.0])]); ys = pd.concat([df[gy], pd.Series([0.0])])
            pad_x = max((xs.max() - xs.min()) * 0.08, 1.0); pad_y = max((ys.max() - ys.min()) * 0.08, 1.0)
            x0, x1 = xs.min() - pad_x, xs.max() + pad_x
            y0, y1 = ys.min() - pad_y, ys.max() + pad_y
            # Shade the area that beats growth alone on both objectives.
            if x1 > 0 and y1 > 0:
                fig.add_shape(type="rect", x0=max(x0, 0), y0=max(y0, 0), x1=x1, y1=y1, line=dict(width=0),
                              fillcolor="rgba(31,107,82,0.07)", layer="below")
            fig.add_hline(y=0, line=dict(color="#9AA39E", width=1, dash="dot"))
            fig.add_vline(x=0, line=dict(color="#9AA39E", width=1, dash="dot"))
            hover = ("Carbon benefit %{x:,.0f} tCO₂e/yr<br>Heat relief %{y:,.0f} residents<br>"
                     "Wetlands %{customdata[0]:.0f} ha · trees %{customdata[1]:.0f} ha · roofs %{customdata[2]:.0f} ha"
                     "<br>Infill %{customdata[3]:.0f}%")
            cd_cols = ["wetland_ha", "canopy_ha", "roof_ha", "infill"]
            dom_all = df[~df["pareto"]]
            dom = dom_all.sample(n=min(60, len(dom_all)), random_state=1)
            keep = dict(marker=dict(opacity=1))
            fig.add_trace(go.Scatter(x=dom[gx], y=dom[gy], mode="markers", name="Other placements", legendrank=3,
                                     customdata=dom[cd_cols], hovertemplate=hover + "<extra></extra>",
                                     marker=dict(color="#C9D0CB", size=9, line=dict(color="#FFFFFF", width=1)),
                                     selected=keep, unselected=keep))
            fig.add_trace(go.Scatter(x=front[gx], y=front[gy], mode="lines+markers", name="Best trade-offs", legendrank=1,
                                     customdata=front[cd_cols], hovertemplate=hover + "<extra>Click to select</extra>",
                                     line=dict(color="#1F6B52", width=3, shape="spline"),
                                     marker=dict(color="#1F6B52", size=14, line=dict(color="#FFFFFF", width=2)),
                                     selected=keep, unselected=keep))
            fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers+text", name="Growth alone (no NBS)", legendrank=4,
                                     text=["Growth alone"], textposition="bottom left", hoverinfo="skip",
                                     textfont=dict(size=12, color="#5B6560"),
                                     marker=dict(symbol="diamond", color="#5B6560", size=13), selected=keep, unselected=keep))
            fig.add_trace(go.Scatter(x=[sel[gx]], y=[sel[gy]], mode="markers", name="Selected", legendrank=2, hoverinfo="skip",
                                     marker=dict(color="#B5541C", size=18, line=dict(color="#FFFFFF", width=3)),
                                     selected=keep, unselected=keep))
            fig.add_annotation(x=sel[gx], y=sel[gy], yshift=26, text="<b>Selected</b>", showarrow=False,
                               font=dict(color="#FFFFFF", size=13), bgcolor="#16211C", borderpad=5)
            axis = dict(gridcolor="#EEF0ED", zeroline=False, showline=True, linecolor="#9AA39E",
                        tickfont=dict(size=13, color="#3D4842"), title_font=dict(size=14, color="#16211C"))
            fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#FFFFFF",
                              paper_bgcolor="#FFFFFF", clickmode="event+select", dragmode=False,
                              font=dict(family="Source Sans 3, sans-serif"),
                              hoverlabel=dict(bgcolor="#16211C", font=dict(color="#FFFFFF", size=13)),
                              legend=dict(orientation="h", y=-0.16, x=0, font=dict(size=13)),
                              xaxis=dict(title="Carbon benefit vs. growth alone, tCO₂e per year  →", range=[x0, x1], **axis),
                              yaxis=dict(title="Heat relief vs. growth alone, residents  →", range=[y0, y1], **axis))
            st.plotly_chart(fig, key=chart_key, on_select="rerun", selection_mode="points", width="stretch",
                            config={"displayModeBar": False})
            note = ("one placement beats all others on both, so there is no trade-off within this budget"
                    if len(front) == 1 else f"{len(front)} are best trade-offs: none of the others beats them on both")
            st.caption(f"{len(df)} feasible placements within {st.session_state['opt_budget']} ha; {note}. "
                       "Growth alone: the housing set in the sidebar with no trees, roofs or wetlands.")

        with o_right, st.container(key="opt_right"):
            st.markdown(selected_panel_html(sel.carbon_gain, sel.heat_gain, sel.wetland_ha, sel.canopy_ha, sel.roof_ha,
                                            sel.infill, sel.land_ha, int(st.session_state["opt_budget"])),
                        unsafe_allow_html=True)

            def load_selected(row=sel):
                for key in ("infill", "canopy", "roofs", "wetland_ha"):
                    st.session_state[key] = int(row[key])

            b1, b2 = st.columns(2)
            b1.button("Load as scenario", on_click=load_selected, type="primary", width="stretch",
                      help="Sets the sidebar levers to this option.")
            if b2.button("Add to compare", disabled=len(st.session_state["saved"]) >= MAX_SLOTS, width="stretch"):
                st.session_state["saved"].append({"name": f"Optimised {sel_i + 1}", "levers": {
                    **asdict(lv), **{k: int(sel[k]) for k in ("infill", "canopy", "roofs", "wetland_ha")}}})
                st.rerun()

    st.markdown('<p class="foot-note">The optimiser does not choose for planners: it narrows hundreds of placements '
                'to the ones worth discussing.</p>', unsafe_allow_html=True)

# ---------------- tab 4: method ----------------
with tab_method:
    st.markdown('<div class="section-head"><div><div class="sec-label">Data</div>'
                f'<div class="card-title">Data sources · {study.municipality}</div></div>'
                '<div class="card-sub">Every layer the model uses, with its resolution and licence</div></div>',
                unsafe_allow_html=True)
    _src = pd.DataFrame([
        ["Land cover, tree canopy and height", "NMD2023 v2.1 base layer and object height/cover layer, Naturvårdsverket", "10 m, aggregated to 100 m", "CC0 (open)"],
        ["Soil type (peat vs. mineral)", "SGU Jordarter 1:25 000–1:100 000 (main and thin surface layers)",
         soil_survey_text(grid) if grid.soil is not None
         else f"Not yet loaded for {study.municipality}", "CC0 (open)"],
        ["Farmland and quality class", "Jordbruksverket field blocks (jordbruksblock), 2025; quality: soil-based indicator from "
         "SLU's DSMS 2025 (clay, sand, organic flag; Piikki & Söderström 2019), as the official åkermarksklassning exists only "
         "as a 1970s map" + ("" if grid.fq_weight is not None else f" (indicator not available for {study.municipality})"),
         "Block polygons, aggregated to 100 m" if grid.farm is not None else f"Not yet loaded for {study.municipality}",
         "Open data (Jordbruksverket); DSMS CC BY 4.0 (SLU)"],
        ["Land surface temperature", "Landsat 8/9 Collection 2", "30 m", "Open"],
        ["Land surface temperature, summer", "Landsat 8 and 9, June–August 2022–2026, median of clear scenes (Earth Engine); "
         "brightness temperature with NDVI-based emissivity, calibrated to the USGS Collection 2 product, which has gaps in Stockholm",
         "30 m, averaged to 100 m" if grid.lst is not None else f"Not yet loaded for {study.municipality}",
         "Public domain (USGS)"],
        ["Hot-day air temperature (heat model)", "NMD land cover with Kc and albedo from FAO-56 and Oke (1987); "
         "shade per class from NMD objects 5–45 m; weights calibrated on Landsat; reference temperature 27 °C and "
         "urban heat island 3 °C are judgement until checked against SMHI stations", "10 m, averaged to 100 m", "—"],
        ["Public-transport stations (rail, metro, tram, bus terminal)", "OpenStreetMap via Overpass, December 2026; ferries left out",
         "Points; distance to nearest station per 100 m cell" if grid.stations else f"Not yet loaded for {study.municipality}",
         "ODbL (© OpenStreetMap contributors)"],
        ["Elevation, rainfall and catchments (water model)", "Copernicus GLO-30 DEM; ERA5-Land mean annual precipitation "
         "2015–2024; SMHI SVAR 2022 sub-catchments", "30 m; 9 km resampled to 30 m; polygons",
         "Copernicus DEM licence; Copernicus licence; SMHI open data"],
        ["Population (total, by sex, by five-year age group)", "SCB statistik på rutor, 31 December 2025",
         "1 km squares spread to 100 m by building share; border squares scaled by area inside the municipality"
         if grid.pop is not None else f"Not yet loaded for {study.municipality}", "Open data (SCB)"],
        ["Car travel", "Kolada (from Trafikanalys): km per car and cars per 1,000 residents, 2024; Ewing & Cervero (2010)",
         "Municipality", "Open data"],
    ], columns=["Layer", "Source", "Resolution", "Licence"])
    st.markdown(_src.to_html(index=False, classes="src-table", border=0, escape=True), unsafe_allow_html=True)
