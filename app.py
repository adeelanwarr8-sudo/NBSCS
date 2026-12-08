"""NBS-CarbonSim: Streamlit user interface.

Run with:  streamlit run app.py

The interface is complete. Carbon (carbon.py), transport (transport.py, a calibrated proxy) and farmland
results use cited values; air-temperature and nutrient results are still illustrative placeholders
(see kpis.py) until InVEST and the surrogate are built.
"""

import json
from dataclasses import asdict
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import aoi

from grid import COLS, ROWS, build_kristianstad, load_real_grid
from kpis import Accounting, compute_kpis, fmt, out_of_range, phosphorus_export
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


def current_levers() -> Levers:
    return Levers(**{k: int(st.session_state[k]) for k in LEVER_KEYS})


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
    st.button("Draw a green corridor", disabled=True, width="stretch",
              help="Available once the map runs on georeferenced data.")

    st.markdown("### Accounting")
    period = st.selectbox("Accounting period", [20, 30, 50], format_func=lambda y: f"{y} years")
    gwp = st.selectbox("GWP set", ["AR5", "AR6"], format_func=lambda g: f"IPCC {g}")
    ev = st.slider("Electric car share, 2040 (%)", 0, 100, 60, step=10,
                   help="Share of car kilometres driven electrically. Today about 19% of cars registered in "
                        "Stockholm municipality and 5% in Kristianstad are electric (Kolada, 2024).")
    acc = Accounting(period_years=period, gwp=gwp, ev_share=ev)

    st.markdown("### Scenarios")
    saved = st.session_state["saved"]
    st.caption(f"{len(saved)} of {MAX_SLOTS} slots used: " + ", ".join(s["name"] for s in saved))
    full = len(saved) >= MAX_SLOTS
    new_name = st.text_input("Scenario name", value=f"Scenario {len(saved) + 1}", disabled=full)
    if st.button("All 4 slots used" if full else "Save as scenario", disabled=full, type="primary",
                 width="stretch"):
        saved.append({"name": new_name.strip() or f"Scenario {len(saved) + 1}", "levers": asdict(current_levers())})
        st.rerun()

grid = grid_for(study)
lv = current_levers()
sc = apply_levers(grid, lv)
kpis = compute_kpis(grid, sc, lv, acc)

# ---------------- header ----------------
head_l, head_r = st.columns([5, 1])
with head_l:
    st.markdown('<div class="app-bar"><span class="app-title">NBS-CarbonSim</span>'
                '<span class="chip-warn">Partly illustrative · see Method</span></div>', unsafe_allow_html=True)
with head_r:
    with st.popover("Export", width="stretch"):
        settings = {"study_area": {"municipality": study.municipality, "area_km2": round(study.area_km2, 2),
                                   "type": "custom" if area_choice == "Custom area" else "preset"}, "levers": asdict(lv), "accounting": asdict(acc),
                    "exported": date.today().isoformat(), "engine": "v0.4 (carbon, transport and farmland modules; cooling and nutrients illustrative)"}
        st.download_button("Scenario settings (JSON)", json.dumps(settings, indent=2), "nbs_carbonsim_scenario.json",
                           "application/json", width="stretch")
        kpi_df = pd.DataFrame([{"result": k.title, "central": k.central, "low": k.low, "high": k.high,
                                "unit": k.unit, "module": k.module, "method": k.method} for k in kpis])
        st.download_button("Results table (CSV)", kpi_df.to_csv(index=False), "nbs_carbonsim_results.csv",
                           "text/csv", width="stretch")
        st.button("Scenario map (GeoPackage)", disabled=True, width="stretch",
                  help="Needs georeferenced grid data from the pipeline.")
        st.button("Two-page summary (PDF)", disabled=True, width="stretch",
                  help="Planned: generated with WeasyPrint.")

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
        left, right = st.columns([1.75, 1], gap="large")
        with left:
            c1, c2, c3 = st.columns([1.3, 1, 1])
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
            layer = c1.selectbox("Layer", layers)
            basemap = c2.radio("Basemap", ["Map", "Satellite"], index=1, horizontal=True, key="basemap")
            outline = c3.checkbox("Outline changed cells", value=True)
            show_st = c3.checkbox("Show stations", value=grid.stations, disabled=not grid.stations)
            s1, s2 = st.columns([3, 1])
            swipe = s1.slider("Swipe: baseline on the left, scenario on the right", 0, 100, 50, step=2)
            opacity = s2.slider("Grid opacity", 0.2, 1.0, 0.8, step=0.1)
            st.markdown(f"#### {study.municipality} · {layer.lower()}")
            st.caption(f"{int(grid.mask.sum()):,} cells of 100 m from {grid.source} · "
                       f"{int(sc.changed.sum())} cells changed in this scenario")
            st.plotly_chart(real_grid_map(grid, sc, layer, swipe, outline, lv.roofs, basemap, study,
                                          aoi.municipality(study.municipality), opacity,
                                          stations_for(study.municipality, study.geometry.wkb) if show_st else None),
                            width="stretch", config={"displayModeBar": False, "scrollZoom": True})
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
        left, right = st.columns([1.75, 1], gap="large")
        with left:
            c1, c2 = st.columns([1.3, 1])
            layer = c1.selectbox("Layer", ["Land cover", "Heat mitigation (HMI)", "Nutrient retention", "Farmland quality"])
            outline = c2.checkbox("Outline changed cells", value=True)
            swipe = st.slider("Swipe: baseline on the left, scenario on the right", 0, 100, 50, step=2)
            st.markdown(f"#### Demo grid · {layer.lower()}")
            st.caption(f"100 m grid ({COLS} × {ROWS} cells, synthetic) · {int(sc.changed.sum())} cells changed in this scenario")
            st.plotly_chart(map_figure(grid, sc, layer, swipe, outline, lv.roofs), width="stretch",
                            config={"displayModeBar": False})
            st.markdown(legend_html(layer), unsafe_allow_html=True)

    with right:
        st.markdown("#### Impacts vs. baseline")
        st.caption("Central value, with low to high range")
        oor = out_of_range(lv)
        if oor:
            st.warning("**Outside the surrogate's training range:** " + ", ".join(oor) +
                       ". Emulated results may be unreliable.")
            st.button("Run full engine (about 4 min)", disabled=True,
                      help="Connects to the offline InVEST pipeline once it is built.")
        if sc.unmet_residents > 0:
            st.error(f"**{sc.unmet_residents:,} residents not housed.** Raise infill or relax the edge "
                     f"restriction to meet the {lv.demand:,} target.")
        st.markdown(kpi_cards(kpis), unsafe_allow_html=True)
        st.markdown('<p class="small-note">Exact: computed live from parameter tables. Emulated: surrogate trained on '
                    'InVEST runs, shown with its test error. Land conversions are counted once, in carbon.</p>',
                    unsafe_allow_html=True)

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
                               [phosphorus_export(s_sc) for _, s_sc, _ in results], True, 0))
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
for _k, (_key, _lbl, _dflt) in WEIGHT_KEYS.items():
    st.session_state.setdefault(_key, _dflt)
st.session_state.setdefault("opt_ver", 0)


def run_optimiser():
    weights = {k: st.session_state[key] for k, (key, _, _) in WEIGHT_KEYS.items()}
    df = search(grid, current_levers(), acc, int(st.session_state["opt_budget"]), weights)
    st.session_state["opt_df"] = df
    front = df[df["pareto"]].reset_index(drop=True)
    st.session_state["opt_sel"] = int(front["score"].idxmax()) if len(front) else 0
    st.session_state["opt_ver"] += 1  # new chart key clears the old click selection


_opt_key = (study.municipality, round(study.area_km2, 3), grid.real)
if st.session_state["opt_df"] is None or st.session_state.get("opt_key") != _opt_key:
    run_optimiser()
    st.session_state["opt_key"] = _opt_key

with tab_opt:
    o_left, o_mid, o_right = st.columns([0.95, 1.95, 1.5], gap="medium")

    with o_left, st.container(key="opt_left"):
        st.markdown('<div class="sec-label">Budget</div>', unsafe_allow_html=True)
        st.number_input("Land for NBS (ha)", 20, 400, step=10, key="opt_budget")
        st.text_input("Cost ceiling (MSEK)", value="", placeholder="Not used yet")
        st.markdown('<div class="sec-label">Objective weights</div>', unsafe_allow_html=True)
        for _k, (key, lbl, _) in WEIGHT_KEYS.items():
            st.slider(lbl, 0, 100, key=key)
        st.button("Run optimiser", type="primary", width="stretch", on_click=run_optimiser)
        st.caption("Placeholder search over lever settings. The full tool runs NSGA-II on the surrogate.")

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

    if front is None or front.empty:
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
            st.caption(f"{len(df)} feasible placements within {st.session_state['opt_budget']} ha; "
                       f"{len(front)} are Pareto-optimal. Showing {len(dom)} of {len(dom_all)} dominated placements.")

        with o_right, st.container(key="opt_right"):
            st.markdown(selected_panel_html(sel.carbon, sel.heat, sel.wetland_ha, sel.canopy_ha, sel.roof_ha,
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
    st.markdown(f"### Method · {study.municipality}")
    st.caption("Engine v0.4 · parameters v0.4 · surrogate not yet trained")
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
             "[CONFIRM]"],
            ["Land surface temperature", "Landsat 8/9 Collection 2", "30 m", "Open"],
            ["Land surface temperature, summer", "Landsat 8 and 9, June–August 2022–2026, median of clear scenes (Earth Engine); "
             "brightness temperature with NDVI-based emissivity, calibrated to the USGS Collection 2 product, which has gaps in Stockholm",
             "30 m, averaged to 100 m" if grid.lst is not None else f"Not yet loaded for {study.municipality}",
             "Public domain (USGS)"],
            ["Air temperature, evapotranspiration", "SMHI stations; ERA5-Land", "Station; 9 km", "Open"],
            ["Public-transport stations (rail, metro, tram, bus terminal)", "OpenStreetMap via Overpass, December 2026; ferries left out",
             "Points; distance to nearest station per 100 m cell" if grid.stations else f"Not yet loaded for {study.municipality}",
             "ODbL (© OpenStreetMap contributors)"],
            ["Elevation and catchments", "Lantmäteriet elevation model; SMHI sub-catchments", "[CONFIRM]", "[CONFIRM]"],
            ["Population (total, by sex, by five-year age group)", "SCB statistik på rutor, 31 December 2025",
             "1 km squares spread to 100 m by building share; border squares scaled by area inside the municipality"
             if grid.pop is not None else f"Not yet loaded for {study.municipality}", "Open data (SCB)"],
            ["Car travel", "Trafikanalys vehicle mileage; national travel survey", "Municipality", "Open"],
        ], columns=["Layer", "Source", "Resolution", "Licence"]), hide_index=True, width="stretch")
    with m_right:
        st.markdown("#### Surrogate performance")
        st.dataframe(pd.DataFrame([["Air-temperature change", "[TBD]", "[TBD]"],
                                   ["Residents in hottest 10%", "[TBD]", "[TBD]"],
                                   ["N and P export", "[TBD]", "[TBD]"]],
                                  columns=["Result", "R²", "Mean error"]), hide_index=True, width="stretch")
        st.caption("Target: R² ≥ 0.95 and under 5% error on held-out scenarios. Training range: canopy up to +30%, "
                   "wetlands up to 120 ha, green roofs up to 50%.")

    st.markdown("#### How each result is calculated")
    st.dataframe(pd.DataFrame([
        ["Net carbon flux", "Change in ongoing rates (tree growth, forest removals, drained and rewetted peat, wetland CH₄) plus the one-off stock change spread over the accounting period", "Exact",
         "CO₂, CH₄ and N₂O, IPCC AR5 GWP by default; peat from the SGU soil map; range = 5th–95th percentile of 500 parameter draws"],
        ["Change in carbon stock", "Four pools (above- and below-ground biomass, dead organic matter, soil) per cell, InVEST Carbon logic; one-off change from converting land", "Exact",
         "Swedish forest and farmland soil data, else IPCC Tier 1; biomass losses at once, tree gains only through growth; newly built land loses soil carbon on its sealed share and gets no lawn credit"],
        ["Avoided transport emissions", "Infill residents × (car km at the town edge − car km where they live) × fleet emission factor; car km per resident = log-linear function of residents per km² (1 km), distance to the centre and to the nearest station", "Exact (proxy)",
         "Ewing & Cervero (2010) elasticities −0.04, +0.22, +0.05; intercept fitted so each municipality's mean equals its registered car km per resident in 2024 (Stockholm 4,293, Kristianstad 6,273 km); fleet factor mixes 135 g/km non-electric and 10 g/km electric by the slider; range = 5th–95th percentile of 200 draws"],
        ["Air temperature, residents in hottest cells", "InVEST Urban Cooling, calibrated on Landsat and SMHI data", "Emulated", "Air temperature on a hot summer day"],
        ["Residents in hottest 10% of cells (now)", "Change in residents living in the 10% hottest populated cells (baseline threshold); new homes add residents", "Emulated", "Landsat surface temperature with 200 m neighbourhood cooling; scenario changes from class averages; also reported for children 0–4, aged 65+ and 80+, and women"],
        ["N and P export", "InVEST Nutrient Delivery Ratio", "Emulated", "Swedish leaching coefficients; relative change"],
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
                "- Costs enter only as a budget limit in the optimiser.\n"
                "- Carbon, transport and farmland use cited values. **Air-temperature and nutrient results still use "
                "illustrative coefficients** until their modules are built.")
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
