# NBS-CarbonSim: user interface (v0.1)

Streamlit interface for NBS-CarbonSim, a spatial decision-support prototype for comparing land-use and nature-based solution (NBS) scenarios. This version implements the full interface from Section 10 of the technical design document, on a synthetic Kristianstad grid.

> **Status:** the interface is complete and working. The numbers behind it are **illustrative placeholders**, not model output. The map is a synthetic 48 × 30 grid of 100 m cells, not real land-cover data.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app applies its own green theme if no Streamlit theme is configured. To use `config.toml` instead (recommended for deployment, including Streamlit Community Cloud):

```bash
mkdir -p .streamlit && cp config.toml .streamlit/config.toml
```

Tested with Python 3.13, Streamlit 1.68, Plotly 7.2, NumPy 2.5 and pandas 3.0.

## Files

All files sit in one flat folder.

| File | Purpose |
| --- | --- |
| `app.py` | The interface: sidebar controls, header with export, and the four tabs |
| `aoi.py` | Study areas: the two presets and the rules for custom areas |
| `aoi_stockholm_municipality.geojson` | Stockholm preset: the whole municipality (SCB boundary) |
| `aoi_kristianstad_municipality.geojson` | Kristianstad municipality boundary (SCB), used to check custom areas |
| `aoi_kristianstad_core.geojson` | Kristianstad preset (core): SCB urban area + 2 km buffer, united with the Helge å Ramsar site, clipped to the municipality; 180 km² |
| `make_kristianstad_core.py` | Rebuilds the core from the SCB urban-area and Naturvårdsverket Ramsar files (not stored in the repository) |
| `grid.py` | Synthetic 100 m analysis grid for the Kristianstad preset; class codes and colours (design doc §5) |
| `scenarios.py` | Rule-based scenario generator: infill, edge growth with fixed housing demand, canopy, wetlands (§5.3) |
| `kpis.py` | The eight results, out-of-range check and map layers. **Coefficients are placeholders** (§6–8) |
| `optimiser.py` | Placeholder search with Pareto front and weighted scoring (§9.5) |
| `ui.py` | Styling, results cards, legend and the Plotly map |
| `config.toml` | Streamlit theme; copy to `.streamlit/` for deployment |
| `requirements.txt` | Python dependencies |

## Study areas

| Option | Area | Cells (100 m) |
| --- | --- | --- |
| Stockholm (whole municipality) | 176 km² | about 17,600 |
| Kristianstad (core area) | 180 km² | about 18,000 |
| Custom area | 1–50 km² on the public demo, up to 250 km² on a server | up to 5,000 or 25,000 |

Custom areas (GeoJSON, GeoPackage or zipped shapefile) must lie within Stockholm or Kristianstad municipality. Parts outside are clipped off and reported; areas entirely outside are refused. The longest side may be at most 25 km. A 200 m tolerance applies at the boundary, because the SCB boundaries are simplified. Set the environment variable `NBS_DEPLOYMENT=server` to use the 250 km² limit.

Municipal and urban-area boundaries: SCB. Ramsar site: Naturvårdsverket. Basemap: © OpenStreetMap contributors; satellite imagery: Esri World Imagery.

## What works

- **Map and impacts:** four map layers (land cover, heat mitigation, nutrient retention, farmland quality), a swipe slider between baseline and scenario, changed-cell outlines and cell hover details.
- **Eight results cards:** net carbon flux, change in carbon stock, avoided transport emissions, hot-day air temperature, residents in the hottest 10% of cells, N and P export, quality-weighted arable land lost and greenfield land take. Each card shows a range and is tagged Exact or Emulated.
- **Warnings:** unhoused residents when infill and edge restriction cannot meet the housing target; out-of-range alert when levers exceed the surrogate's training range.
- **Accounting settings:** period, GWP set and electric-car share change the results.
- **Scenarios:** save up to four. Compare shows them as cards with their lever settings, an indicator table with coloured values and bars, and plain-language trade-off notes.
- **Optimise:** three cards as in the mockup. Set a land budget and objective weights, run the search, then click any green dot on the trade-off chart to inspect that placement. The best weighted option is preselected. "Load as scenario" sets the sidebar levers; "Add to compare" saves it as a scenario.
- **Export:** scenario settings (JSON) and results (CSV). GeoPackage and PDF exports are shown but disabled until real data is connected.
- **Method:** data sources, how each result is calculated, surrogate performance placeholders and limitations.

## What is still placeholder

| Item | Replaced by |
| --- | --- |
| Synthetic grid in `grid.py` | Pipeline grid from NMD, SGU, Jordbruksverket and SCB data (§4–5) |
| Coefficients in `kpis.py` | Carbon module with cited parameter tables, transport VKT model, farmland weights (§6, §8) |
| Cooling and nutrient results | Surrogate trained on InVEST Urban Cooling and NDR runs (§7, §9) |
| `optimiser.py` random search | NSGA-II (`pymoo`) on the surrogate (§9.5) |
| Synthetic grid under every study area | Real 100 m grid cut from the municipality-wide grid (plan step 2) |
| Values marked [TBD] or [CONFIRM] | Validation results and licence checks (§11, §14) |

Every placeholder is isolated in one module, so each can be swapped without touching `app.py`.
