"""NBS-CarbonSim: Streamlit user interface.

Run with:  streamlit run app.py

The interface is complete; the numbers behind it are illustrative placeholders
(see kpis.py) until the carbon, transport, farmland and surrogate modules are built.
"""

import json
from dataclasses import asdict
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from grid import COLS, ROWS, build_kristianstad
from kpis import Accounting, compute_kpis, fmt, out_of_range, phosphorus_export
from optimiser import search
from scenarios import Levers, apply_levers
from ui import CSS, compare_table_html, kpi_cards, legend_html, map_figure, notes_html, scenario_cards_html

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
def get_grid():
    return build_kristianstad()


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


grid = get_grid()
init_state()

# ---------------- sidebar: controls ----------------
with st.sidebar:
    st.markdown("### Study area")
    area = st.radio("Study area", ["Stockholm", "Kristianstad", "Custom AOI"], index=1, horizontal=True,
                    label_visibility="collapsed")
    if area != "Kristianstad":
        st.info(f"The {area} preset is not loaded yet. Showing Kristianstad.")
    st.number_input("New residents to house by 2040", min_value=0, max_value=12000, step=500, key="demand")

    st.markdown("### Growth levers")
    st.slider("Infill intensity (%)", 0, 100, step=5, key="infill",
              help="Low-density cells within 800 m of the station become dense, nearest first.")
    st.slider("Edge-growth restriction (%)", 0, 100, step=5, key="restrict",
              help="Caps new building on farmland at the town edge.")

    st.markdown("### Nature-based solutions")
    st.slider("Tree canopy increase (%)", 0, 40, step=5, key="canopy")
    st.slider("Green roofs (% of eligible roofs)", 0, 60, step=5, key="roofs")
    st.slider("Wetland restoration (ha)", 0, 150, step=10, key="wetland_ha",
              help="Helge å floodplain farmland, lowest cells first.")
    st.button("Draw a green corridor", disabled=True, width="stretch",
              help="Available once the map runs on georeferenced data.")

    st.markdown("### Accounting")
    period = st.selectbox("Accounting period", [20, 30, 50], format_func=lambda y: f"{y} years")
    gwp = st.selectbox("GWP set", ["AR5", "AR6"], format_func=lambda g: f"IPCC {g}")
    ev = st.slider("Electric car share, 2040 (%)", 0, 100, 60, step=10)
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

lv = current_levers()
sc = apply_levers(grid, lv)
kpis = compute_kpis(grid, sc, lv, acc)

# ---------------- header ----------------
head_l, head_r = st.columns([5, 1])
with head_l:
    st.markdown('<div class="app-bar"><span class="app-title">NBS-CarbonSim</span>'
                '<span class="chip-warn">Illustrative values · not model output</span></div>', unsafe_allow_html=True)
with head_r:
    with st.popover("Export", width="stretch"):
        settings = {"study_area": "Kristianstad", "levers": asdict(lv), "accounting": asdict(acc),
                    "exported": date.today().isoformat(), "engine": "v0.1 (illustrative)"}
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

# ---------------- tab 1: map and impacts ----------------
with tab_map:
    left, right = st.columns([1.75, 1], gap="large")
    with left:
        c1, c2 = st.columns([1.3, 1])
        layer = c1.selectbox("Layer", ["Land cover", "Heat mitigation (HMI)", "Nutrient retention", "Farmland quality"])
        outline = c2.checkbox("Outline changed cells", value=True)
        swipe = st.slider("Swipe: baseline on the left, scenario on the right", 0, 100, 50, step=2)
        st.markdown(f"#### Kristianstad · {layer.lower()}")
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

    st.markdown("### Compare scenarios · Kristianstad")
    st.caption(f"All {len(results)} scenarios aim to house {lv.demand:,} new residents by 2040 "
               "(any shortfall shows under Residents not housed). Changes are shown against the baseline.")
    st.markdown(scenario_cards_html([(s["name"], lever_summary(s["levers"])) for s, _, _ in results]),
                unsafe_allow_html=True)

    table_rows = []
    for idx, k0 in enumerate(results[0][2]):
        vals = [s_k[idx].central for _, _, s_k in results]
        title = {"nexp": "Nitrogen export to Hanöbukten"}.get(k0.key, k0.title)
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
with tab_opt:
    st.markdown("### Optimise NBS placement")
    o_left, o_mid, o_right = st.columns([1, 2.2, 1.3], gap="large")
    with o_left:
        budget = st.number_input("Land for NBS (ha)", 20, 400, 150, step=10)
        st.text_input("Cost ceiling (MSEK)", value="", placeholder="Not used yet")
        st.markdown("**Objective weights**")
        w = {"carbon": st.slider("Carbon", 0, 100, 40), "heat": st.slider("Heat relief", 0, 100, 35),
             "nutrient": st.slider("Nutrient retention", 0, 100, 15), "farmland": st.slider("Farmland protected", 0, 100, 10)}
        if st.button("Run optimiser", type="primary", width="stretch"):
            st.session_state["opt_df"] = search(grid, lv, acc, budget, w)
        st.caption("Placeholder search over lever settings. The real tool runs NSGA-II on the surrogate.")

    df = st.session_state["opt_df"]
    if df is None or df.empty:
        o_mid.info("Set a budget and weights, then run the optimiser.")
    else:
        front = df[df["pareto"]].reset_index(drop=True)
        labels = [f"Option {i + 1}: carbon {fmt(-r.carbon)} tCO₂e/yr, heat relief {r.heat:,.0f}"
                  for i, r in front.iterrows()]
        best_idx = int(front["score"].idxmax())
        with o_right:
            choice = st.selectbox("Selected option", range(len(front)), index=best_idx, format_func=lambda i: labels[i])
            sel = front.iloc[choice]
            st.caption("Pre-selected: highest weighted score")
            m1, m2 = st.columns(2)
            m1.metric("Carbon", f"{fmt(-sel.carbon)}", help="tCO₂e per year")
            m2.metric("Heat relief", f"{sel.heat:,.0f}", help="residents moved out of the hottest 10% of cells")
            st.markdown(
                f"| Measure | Amount |\n|---|---|\n"
                f"| Wetlands, Helge å floodplain | {sel.wetland_ha:.0f} ha |\n"
                f"| Tree canopy | {sel.canopy_ha:.0f} ha (+{sel.canopy:.0f}%) |\n"
                f"| Green roofs | {sel.roof_ha:.0f} ha ({sel.roofs:.0f}%) |\n"
                f"| Infill near the station | {sel.infill:.0f}% |\n"
                f"| Land used | {sel.land_ha:.0f} of {budget} ha |")

            def load_selected(row=sel):
                for key in ("infill", "canopy", "roofs", "wetland_ha"):
                    st.session_state[key] = int(row[key])

            st.button("Load as scenario", on_click=load_selected, type="primary", width="stretch",
                      help="Sets the sidebar levers to this option.")
            if st.button("Add to compare", disabled=len(st.session_state["saved"]) >= MAX_SLOTS,
                         width="stretch"):
                st.session_state["saved"].append({"name": f"Optimised {choice + 1}", "levers": {
                    **asdict(lv), **{k: int(sel[k]) for k in ("infill", "canopy", "roofs", "wetland_ha")}}})
                st.rerun()

        with o_mid:
            fig = go.Figure()
            dom = df[~df["pareto"]]
            fig.add_trace(go.Scatter(x=dom["carbon"], y=dom["heat"], mode="markers", name="Dominated",
                                     marker=dict(color="#B9C1BC", size=8), hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=front["carbon"], y=front["heat"], mode="lines+markers", name="Pareto-optimal",
                                     line=dict(color="#1F6B52", width=2), marker=dict(color="#1F6B52", size=10),
                                     text=labels, hovertemplate="%{text}<extra></extra>"))
            fig.add_trace(go.Scatter(x=[sel.carbon], y=[sel.heat], mode="markers", name="Selected",
                                     marker=dict(color="#B5541C", size=16, line=dict(color="#FFFFFF", width=3))))
            fig.update_layout(height=460, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#FFFFFF",
                              paper_bgcolor="#FFFFFF", legend=dict(orientation="h", y=-0.15),
                              xaxis_title="Carbon reduction (tCO₂e per year)",
                              yaxis_title="Residents moved out of hottest 10% of cells")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            st.caption(f"{len(df)} feasible placements within {budget} ha; {len(front)} are Pareto-optimal.")

# ---------------- tab 4: method ----------------
with tab_method:
    st.markdown("### Method · Kristianstad preset")
    st.caption("Engine v0.1 · parameters v0.1 · surrogate not yet trained")
    m_left, m_right = st.columns([1.6, 1], gap="large")
    with m_left:
        st.markdown("#### Data sources")
        st.dataframe(pd.DataFrame([
            ["Land cover", "Nationella Marktäckedata (NMD), Naturvårdsverket", "10 m", "[CONFIRM]"],
            ["Soil type (peat vs. mineral)", "SGU soil-type map", "[CONFIRM]", "[CONFIRM]"],
            ["Farmland and quality class", "Jordbruksverket field blocks; municipal arable-land class", "Field block", "[CONFIRM]"],
            ["Land surface temperature", "Landsat 8/9 Collection 2", "30 m", "Open"],
            ["Air temperature, evapotranspiration", "SMHI stations; ERA5-Land", "Station; 9 km", "Open"],
            ["Elevation and catchments", "Lantmäteriet elevation model; SMHI sub-catchments", "[CONFIRM]", "[CONFIRM]"],
            ["Population", "SCB population grid", "[CONFIRM]", "[CONFIRM]"],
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
        ["Net carbon flux", "Ongoing rates per class and soil, plus stock change spread over the accounting period", "Exact", "CH₄ from rewetting included; IPCC AR5 GWP by default"],
        ["Change in carbon stock", "Four carbon pools per land-cover class; matches the InVEST Carbon model", "Exact", "Swedish inventory values, else IPCC Tier 1"],
        ["Avoided transport emissions", "New residents × car km by density and station distance × fleet emission factor", "Exact (proxy)", "Compared with housing the same residents at the town edge"],
        ["Air temperature, residents in hottest cells", "InVEST Urban Cooling, calibrated on Landsat and SMHI data", "Emulated", "Air temperature on a hot summer day"],
        ["N and P export", "InVEST Nutrient Delivery Ratio", "Emulated", "Swedish leaching coefficients; relative change"],
        ["Arable land lost, quality-weighted", "Converted hectares × weight by arable-land class", "Exact", "Class 1 = 1.0, class 2 = 0.7, class 3 = 0.4"],
        ["Greenfield land take", "Hectares of non-built land converted to built-up", "Exact", "Wetland conversion reported separately"],
    ], columns=["Result", "Method", "Type", "Main assumption"]), hide_index=True, width="stretch")

    st.markdown("#### Limitations")
    st.markdown("- No building energy use or embodied carbon of construction.\n"
                "- Transport is a density-based proxy, not a transport model.\n"
                "- Some urban carbon values come from studies outside Sweden; their ranges are wider.\n"
                "- Results outside the surrogate's training range are flagged; run the full engine for those.\n"
                "- Costs enter only as a budget limit in the optimiser.\n"
                "- **This version uses a synthetic grid and illustrative coefficients.**")
