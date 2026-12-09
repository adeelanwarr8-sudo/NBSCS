"""NBS-CarbonSim: Streamlit user interface.

Run with:  streamlit run app.py

The interface is complete. Carbon (carbon.py), transport (transport.py, a calibrated proxy) and farmland
results use cited values; air-temperature and nutrient results are still illustrative placeholders
(see kpis.py) until InVEST and the surrogate are built.
"""

import json
import time
from dataclasses import asdict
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
from kpis import TRAINING_RANGE, Accounting, compute_kpis, fmt, out_of_range
from optimiser import search
from scenarios import Levers, apply_levers
from ui import (CSS, real_grid_map, study_area_map, compare_table_html, kpi_cards, legend_html, map_figure, notes_html, scenario_cards_html,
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
    st.session_state.setdefault("saved", [{"name": n, "levers": (asdict(lv) if lv else None)} for n, lv in PRESETS.items()])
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
    area_choice = st.radio("Study area", ["Stockholm", "Kristianstad", "Custom area"], index=1, horizontal=True,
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
    st.number_input("New residents to house by 2040", min_value=0, max_value=12000, step=500, key="demand")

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
    if st.button("All 4 slots used" if full else "Save as scenario", disabled=full, type="primary",
                 width="stretch"):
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
            st.caption("Runs InVEST Urban Cooling and NDR on this scenario in about 5 minutes. Not connected: add a "
                       "GitHub token to the app's secrets (see engine_client.py).")
            st.button("Run full engine", disabled=True, width="stretch")
            return
        if job is None:
            if st.button("Run full engine (about 5 min)", type="primary", width="stretch"):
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
                st.error(f"The run failed ({s['conclusion']}). [Open the run]({s['url']})")
                if st.button("Try again", width="stretch"):
                    jobs.pop(key)
                    st.rerun()
                return
            elif s["state"] == "not_found":
                # GitHub lists a dispatched run only after a short delay, so a missing run is normal at first.
                waited = time.time() - job.get("started", 0)
                if waited < 180:
                    st.info(f"Run {job['job_id']}: starting on GitHub. It can take up to a minute to appear; "
                            "press Check again shortly.")
                    st.button("Check again", width="stretch")
                else:
                    st.error(f"Run {job['job_id']} did not appear on GitHub. Check the Actions page of the repository, "
                             "or start the run again.")
                    if st.button("Start again", width="stretch"):
                        jobs.pop(key)
                        st.rerun()
                return
            else:
                st.info(f"Run {job['job_id']}: {s['state'].replace('_', ' ')}. "
                        + (f"[Follow it on GitHub]({s['url']})" if s["url"] else ""))
                st.button("Check again", width="stretch")
                return
        r = job["result"]
        rows = [("Hot-day air temperature, °C where residents live", r["cool_c"], r["surrogate"]["cool_c"], 3),
                ("N export, kg per year", r["n_exp_kg"], r["surrogate"]["n_exp_kg"], 0),
                ("P export, kg per year", r["p_exp_kg"], r["surrogate"]["p_exp_kg"], 1)]
        if "hot_residents" in r:
            rows.insert(1, ("Residents in hottest 10% of cells", r["hot_residents"], None, 0))
        st.dataframe(pd.DataFrame([
            [name, fmt(a, d), fmt(b, d) if b is not None else "see card",
             f"{100 * (b - a) / abs(a):+.0f}%" if b is not None and abs(a) > 1e-12 else ""]
            for name, a, b, d in rows], columns=["Result", "InVEST", "Surrogate", "Surrogate vs InVEST"]),
            hide_index=True, width="stretch")
        st.caption(f"InVEST on {r['cells_covered']:,} of {r['cells_in_area']:,} cells; ran in {r['minutes']} min.")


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

tab_map, tab_cmp, tab_opt, tab_method = st.tabs(["Map and impacts", "Compare", "Optimise", "Method"])

SURVEY_TYPES = {2: "field survey 1:25 000 (±25 m)", 3: "image interpretation 1:50 000 (±50–100 m)",
                4: "field survey 1:50 000 (±50–75 m)", 5: "image interpretation 1:100 000 (±100–200 m)"}


def soil_survey_text(g) -> str:
    """Share of the study area's land cells by SGU survey method, e.g. for the Method tab."""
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
            c1, c2, c3, c4, c5 = st.columns([1.35, 1.05, 1.15, 1.7, 0.9], gap="medium", vertical_alignment="center")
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
            st.caption(f"{int(grid.mask.sum()):,} cells of 100 m from {grid.source} · "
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
            st.markdown(legend_html(layer), unsafe_allow_html=True)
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

    # Impacts under the map, then the full engine under the cards.
    st.markdown('<div class="section-head"><div><div class="sec-label">Results</div>'
                '<div class="card-title">Impacts vs. baseline</div></div>'
                '<div class="card-sub">Central value, with low to high range</div></div>', unsafe_allow_html=True)
    oor = out_of_range(lv, grid)
    if oor:
        st.warning("**Outside the surrogate's training range:** " + ", ".join(oor) +
                   ". Emulated results may be unreliable; check them with the full engine below.")
    if sc.unmet_residents > 0:
        st.error(f"**{sc.unmet_residents:,} residents not housed.** Raise infill or relax the edge "
                 f"restriction to meet the {lv.demand:,} target.")
    st.markdown(kpi_cards(kpis), unsafe_allow_html=True)
    st.markdown('<p class="small-note">Exact: computed live from parameter tables. Emulated: surrogate trained on '
                'InVEST runs, shown with its test error. Land conversions are counted once, in carbon.</p>',
                unsafe_allow_html=True)
    if grid.real:
        st.markdown('<div class="section-head"><div><div class="sec-label">Check</div>'
                    '<div class="card-title">Full engine (InVEST)</div></div>'
                    '<div class="card-sub">Runs InVEST itself on this scenario to check the emulated results</div></div>',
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
        lvs = Levers(**s["levers"]) if s["levers"] else None
        s_sc, s_k = evaluate(grid, lvs, acc)
        results.append((s, s_sc, s_k))
    names = [s["name"] for s, _, _ in results]

    st.markdown(f"### Compare scenarios · {study.municipality}")
    st.caption(f"All {len(results)} scenarios aim to house {lv.demand:,} new residents by 2040 "
               "(any shortfall shows under Residents not housed). Changes are shown against the baseline.")
    st.markdown(scenario_cards_html([(s["name"], lever_summary(s["levers"])) for s, _, _ in results]),
                unsafe_allow_html=True)

    table_rows = []
    for idx, k0 in enumerate(results[0][2]):
        vals = [s_k[idx].central for _, _, s_k in results]
        title = {"nexp": "Nitrogen export to receiving waters"}.get(k0.key, k0.title)
        table_rows.append((title, k0.unit, vals, k0.lower_is_better, k0.decimals))
        if k0.key == "nexp":
            table_rows.append(("Phosphorus export", "kg P per year",
                               [next(k for k in s_k if k.key == "nexp").extra or 0.0 for _, _, s_k in results], True, 1))
    table_rows.append(("Residents not housed", "persons", [float(s_sc.unmet_residents) for _, s_sc, _ in results], True, 0))
    st.markdown(compare_table_html(names, table_rows), unsafe_allow_html=True)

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
            rc1, rc2 = st.columns([3, 1])
            to_remove = rc1.selectbox("Remove a scenario", removable)
            if rc2.button("Remove", width="stretch"):
                st.session_state["saved"] = [s for s in saved_list if s["name"] != to_remove]
                st.rerun()

# ---------------- tab 3: optimise ----------------
WEIGHT_KEYS = {"carbon": ("w_carbon", "Carbon", 40), "heat": ("w_heat", "Heat relief", 35),
               "nutrient": ("w_nutrient", "Nutrient retention", 15), "farmland": ("w_farmland", "Farmland protected", 10)}
st.session_state.setdefault("opt_budget", 150)
st.session_state.setdefault("opt_cost", 0)
for _k, (_key, _lbl, _dflt) in WEIGHT_KEYS.items():
    st.session_state.setdefault(_key, _dflt)
st.session_state.setdefault("opt_ver", 0)


def run_optimiser():
    weights = {k: st.session_state[key] for k, (key, _, _) in WEIGHT_KEYS.items()}
    ceiling = float(st.session_state.get("opt_cost", 0) or 0)
    df = search(grid, current_levers(), acc, int(st.session_state["opt_budget"]), weights,
                cost_ceiling_msek=ceiling if ceiling > 0 else None)
    st.session_state["opt_df"] = df
    front = df[df["pareto"]].reset_index(drop=True)
    st.session_state["opt_sel"] = int(front["score"].idxmax()) if len(front) else 0
    st.session_state["opt_ver"] += 1  # new chart key clears the old click selection


_opt_key = (study.municipality, round(study.area_km2, 3), grid.real)
if st.session_state.get("opt_key") != _opt_key:  # results belong to one study area; run on request (about 30 s)
    st.session_state["opt_df"] = None
    st.session_state["opt_key"] = _opt_key

with tab_opt:
    o_left, o_mid, o_right = st.columns([0.95, 1.95, 1.5], gap="medium")

    with o_left, st.container(key="opt_left"):
        st.markdown('<div class="sec-label">Budget</div>', unsafe_allow_html=True)
        st.number_input("Land for NBS (ha)", 20, 400, step=10, key="opt_budget")
        st.number_input("Cost ceiling (MSEK, 0 = none)", 0, 5000, step=10, key="opt_cost",
                        help="Construction cost of canopy, green roofs and wetlands, from nbs_costs.csv")
        st.markdown('<div class="sec-label">Objective weights</div>', unsafe_allow_html=True)
        for _k, (key, lbl, _) in WEIGHT_KEYS.items():
            st.slider(lbl, 0, 100, key=key)
        if st.button("Run optimiser", type="primary", width="stretch"):
            with st.spinner("Running NSGA-II…"):
                run_optimiser()
            st.rerun()
        st.caption("NSGA-II (40 candidates × 6 generations) on the same engine as the map, with the InVEST "
                   "surrogates for heat and nutrients.")

    df = st.session_state["opt_df"]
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
            st.info("Set the land budget, cost ceiling and weights, then press **Run optimiser** "
                    "(about 30 seconds).")
    elif front.empty:
        with o_mid, st.container(key="opt_mid"):
            st.info("No feasible placement within this budget. Raise the land budget and run again.")
    else:
        sel_i = min(st.session_state.get("opt_sel", 0), len(front) - 1)
        sel = front.iloc[sel_i]

        with o_mid, st.container(key="opt_mid"):
            st.markdown('<div class="card-title">Trade-off: carbon vs. heat relief</div>'
                        '<p class="card-sub">Each dot is one NBS placement within budget. Dots on the line are '
                        'Pareto-optimal: no other option beats them on both. Click a green dot to inspect it.</p>',
                        unsafe_allow_html=True)
            dom_all = df[~df["pareto"]]
            dom = dom_all.sample(n=min(40, len(dom_all)), random_state=1)
            keep = dict(marker=dict(opacity=1))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=dom["carbon"], y=dom["heat"], mode="markers", name="Dominated", legendrank=2,
                                     marker=dict(color="#B9C1BC", size=8), hoverinfo="skip",
                                     selected=keep, unselected=keep))
            fig.add_trace(go.Scatter(x=front["carbon"], y=front["heat"], mode="lines+markers", name="Pareto-optimal", legendrank=1,
                                     line=dict(color="#1F6B52", width=2, shape="spline"),
                                     marker=dict(color="#1F6B52", size=11), selected=keep, unselected=keep,
                                     hovertemplate="Carbon reduction %{x:,.0f} tCO₂e/yr<br>Heat relief %{y:,.0f} residents"
                                                   "<extra>Click to select</extra>"))
            fig.add_trace(go.Scatter(x=[sel.carbon], y=[sel.heat], mode="markers", name="Selected", legendrank=3, hoverinfo="skip",
                                     marker=dict(color="#B5541C", size=13, line=dict(color="#FFFFFF", width=3)),
                                     selected=keep, unselected=keep))
            fig.add_trace(go.Scatter(x=[sel.carbon], y=[sel.heat], mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(symbol="circle-open", color="#B5541C", size=22, line=dict(width=2)),
                                     selected=keep, unselected=keep))
            fig.add_annotation(x=sel.carbon, y=sel.heat, yshift=26, text="<b>Selected</b>", showarrow=False,
                               font=dict(color="#FFFFFF", size=12), bgcolor="#16211C", borderpad=4)
            fig.update_layout(height=440, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#FFFFFF",
                              paper_bgcolor="#FFFFFF", clickmode="event+select", dragmode=False,
                              legend=dict(orientation="h", y=-0.2, x=0, font=dict(size=11)),
                              xaxis=dict(title="Carbon reduction, tCO₂e per year", gridcolor="#EEF0ED",
                                         zeroline=False, showline=True, linecolor="#9AA39E"),
                              yaxis=dict(title="Residents moved out of the hottest 10% of cells", gridcolor="#EEF0ED",
                                         zeroline=False, showline=True, linecolor="#9AA39E"))
            st.plotly_chart(fig, key=chart_key, on_select="rerun", selection_mode="points", width="stretch",
                            config={"displayModeBar": False})
            st.caption(f"{len(df)} feasible placements within {st.session_state['opt_budget']} ha"
                       + (f" and {st.session_state['opt_cost']} MSEK" if st.session_state.get("opt_cost") else "") + "; "
                       f"{len(front)} are Pareto-optimal. Showing {len(dom)} of {len(dom_all)} dominated placements.")

        with o_right, st.container(key="opt_right"):
            st.markdown(selected_panel_html(sel.carbon, sel.heat, sel.wetland_ha, sel.canopy_ha, sel.roof_ha,
                                            sel.infill, sel.land_ha, int(st.session_state["opt_budget"]),
                                            float(sel.cost_msek)),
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
    st.markdown(f"### Method · {study.municipality}")
    _sm = surrogate.metrics(grid.place) if grid.real else None
    st.caption(f"Engine {exports.ENGINE} · surrogates "
               + (f"trained {_sm['trained']} on {_sm['scenarios_train']} InVEST runs" if _sm else "not trained for this area"))
    m_left, m_right = st.columns([1.6, 1], gap="large")
    with m_left:
        st.markdown("#### Data sources")
        st.dataframe(pd.DataFrame([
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
            ["Hot-day air temperature (InVEST Urban Cooling)", "NMD land cover with Kc and albedo from FAO-56 and Oke (1987); "
             "shade per class from NMD objects 5–45 m; weights calibrated on Landsat; reference temperature 27 °C and "
             "urban heat island 3 °C are judgement until checked against SMHI stations", "10 m, averaged to 100 m", "—"],
            ["Public-transport stations (rail, metro, tram, bus terminal)", "OpenStreetMap via Overpass, December 2026; ferries left out",
             "Points; distance to nearest station per 100 m cell" if grid.stations else f"Not yet loaded for {study.municipality}",
             "ODbL (© OpenStreetMap contributors)"],
            ["Elevation, rainfall and catchments (InVEST NDR)", "Copernicus GLO-30 DEM; ERA5-Land mean annual precipitation "
             "2015–2024; SMHI SVAR 2022 sub-catchments", "30 m; 9 km resampled to 30 m; polygons",
             "Copernicus DEM licence; Copernicus licence; SMHI open data"],
            ["Population (total, by sex, by five-year age group)", "SCB statistik på rutor, 31 December 2025",
             "1 km squares spread to 100 m by building share; border squares scaled by area inside the municipality"
             if grid.pop is not None else f"Not yet loaded for {study.municipality}", "Open data (SCB)"],
            ["Car travel", "Kolada (from Trafikanalys): km per car and cars per 1,000 residents, 2024; Ewing & Cervero (2010)",
             "Municipality", "Open data"],
        ], columns=["Layer", "Source", "Resolution", "Licence"]), hide_index=True, width="stretch")
    with m_right:
        st.markdown("#### Surrogate performance")
        if _sm:
            _t = _sm["targets"]
            st.dataframe(pd.DataFrame([
                ["Hot-day air temperature (°C, residents)", _t["t_air"]["result_r2"], _t["t_air"]["result_mae"], _t["t_air"]["cell_r2"]],
                ["N export (kg per year)", _t["n_exp"]["result_r2"], _t["n_exp"]["result_mae"], _t["n_exp"]["cell_r2"]],
                ["P export (kg per year)", _t["p_exp"]["result_r2"], _t["p_exp"]["result_mae"], _t["p_exp"]["cell_r2"]],
            ], columns=["Result", "R² (result)", "Mean error", "R² (cells)"]), hide_index=True, width="stretch")
            _rng = ", ".join(f"{k} {lo}–{hi}" for k, (lo, hi) in TRAINING_RANGE.items())
            st.caption(f"Held-out test: {_sm['scenarios_test']} scenarios never seen in training (InVEST run on each). "
                       f"Target R² ≥ 0.95. Training range: {_rng}. Ranges on the cards are ± twice the test error.")
        else:
            st.info("No surrogate is trained for this study area: cooling and nutrient results are illustrative. "
                    "Use the full engine, or train one (PIPELINE.md, steps 8–9).")

    st.markdown("#### How each result is calculated")
    st.dataframe(pd.DataFrame([
        ["Net carbon flux", "Change in ongoing rates (tree growth, forest removals, drained and rewetted peat, wetland CH₄) plus the one-off stock change spread over the accounting period", "Exact",
         "CO₂, CH₄ and N₂O, IPCC AR5 GWP by default; peat from the SGU soil map; range = 5th–95th percentile of 500 parameter draws"],
        ["Change in carbon stock", "Four pools (above- and below-ground biomass, dead organic matter, soil) per cell, InVEST Carbon logic; one-off change from converting land", "Exact",
         "Swedish forest and farmland soil data, else IPCC Tier 1; biomass losses at once, tree gains only through growth; newly built land loses soil carbon on its sealed share and gets no lawn credit"],
        ["Avoided transport emissions", "Infill residents × (car km at the town edge − car km where they live) × fleet emission factor; car km per resident = log-linear function of residents per km² (1 km), distance to the centre and to the nearest station", "Exact (proxy)",
         "Ewing & Cervero (2010) elasticities −0.04, +0.22, +0.05; intercept fitted so each municipality's mean equals its registered car km per resident in 2024 (Stockholm 4,293, Kristianstad 6,273 km); fleet factor mixes 135 g/km non-electric and 10 g/km electric by the slider; range = 5th–95th percentile of 200 draws"],
        ["Hot-day air temperature", "Resident-weighted change in afternoon air temperature on a hot day (residents after the scenario); surrogate of InVEST Urban Cooling", "Emulated",
         "Cooling weights calibrated on Landsat (shade 0.1, albedo 0.1, evapotranspiration 0.8); changed cells take the typical make-up of their new class; green roofs as Kc 0.5, albedo 0.2"],
        ["Residents in hottest 10% of cells", "Change in residents living in the 10% hottest populated cells by InVEST air temperature (baseline threshold); new homes add residents", "Emulated", "Also reported for children 0–4, aged 65+ and 80+, and women"],
        ["N and P export", "Change in nitrogen and phosphorus reaching streams; surrogate of InVEST NDR (30 m DEM, SMHI sub-catchments)", "Emulated",
         "Arable 30 kg N, 0.48 kg P per ha (SLU normal leaching); other land from HaV/SMED typical concentrations; sewage plants not included; not yet checked against measured loads"],
        ["Arable land lost, quality-weighted", "Arable block hectares built on × weight by quality level, plus pasture × 0.3 (farmland.py)", "Exact",
         "High (class 1) = 1.0, Medium (class 2) = 0.7, Lower (class 3) = 0.4, no soil data 0.7; Stockholm has no quality layer, so arable counts 1.0. Levels from USDA texture: loams and medium clays High, sandy loams Medium, sands, very heavy clays and organic soils Lower. Range = all weights at their low or high value. Land restored to wetland is not counted. Context: Miljöbalken 3 kap. 4 §"],
        ["Greenfield land take", "Hectares of non-built land converted to built-up", "Exact", "Farmland restored to wetland is reported in the card note as reversible, not as land take"],
    ], columns=["Result", "Method", "Type", "Main assumption"]), hide_index=True, width="stretch")

    st.markdown("#### Limitations")
    st.markdown("- No building energy use or embodied carbon of construction.\n"
                "- Transport is a proxy, not a transport model: elasticities are mostly from US studies, car km "
                "follow where cars are registered (company cars included), and existing residents' driving is unchanged.\n"
                "- Some urban carbon values come from studies outside Sweden; their ranges are wider.\n"
                "- Results outside the surrogate's training range are flagged; run the full engine for those.\n"
                "- Costs are construction costs only (nbs_costs.csv), used as a ceiling in the optimiser.\n"
                "- Air temperature: the reference temperature and heat-island size are not yet set from SMHI stations; "
                "the calibration used Landsat surface temperature, which is not air temperature.\n"
                "- Nutrients: land-based losses only, not yet compared with measured loads.\n"
                "- Not yet tested by planners in workshops (plan step 16).")
    with st.expander("Farmland weights (farmland_weights.csv)"):
        import farmland as _farmland
        st.dataframe(pd.DataFrame([{"Parameter": k, "Low": v["low"], "Central": v["central"], "High": v["high"],
                                    "Unit": v["unit"], "Applies to": v["applies_to"], "Source": v["source"],
                                    "Note": v["note"]} for k, v in _farmland.load_weights().items()]),
                     hide_index=True, width="stretch")
        st.caption(_farmland.MB_NOTE + ". The weights are the model's own and await agreement with the project team.")
    with st.expander("Transport parameters (transport_params.csv)"):
        import transport as _transport
        st.dataframe(pd.DataFrame([{"Parameter": k, "Low": v["low"], "Central": v["central"], "High": v["high"],
                                    "Unit": v["unit"], "Applies to": v["applies_to"], "Source": v["source"],
                                    "Note": v["note"]} for k, v in _transport.load_params().items()]),
                     hide_index=True, width="stretch")
        st.caption("Intercepts a_stockholm and a_kristianstad are written by fit_vkt.py.")
    with st.expander("Carbon parameters (carbon_params.csv)"):
        import carbon as _carbon
        st.dataframe(pd.DataFrame([{"Parameter": k, "Low": v["low"], "Central": v["central"], "High": v["high"],
                                    "Unit": v["unit"], "Applies to": v["applies_to"], "Source": v["source"],
                                    "Note": v["note"]} for k, v in _carbon.load_params().items()]),
                     hide_index=True, width="stretch")
        st.caption("Every value has a source. Values marked as judgement in the source or note column are "
                   "the model's own assumptions and are the first candidates for review.")
