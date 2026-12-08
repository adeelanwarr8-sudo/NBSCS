# NBS-CarbonSim: user interface (v0.3)

Streamlit interface for NBS-CarbonSim, a spatial decision-support prototype for comparing land-use and nature-based solution (NBS) scenarios. This version implements the full interface from Section 10 of the technical design document, on real NMD-based grids for Stockholm and Kristianstad.

> **Status:** the interface is complete and working. **Both Stockholm and Kristianstad run on real 100 m grids** built from NMD2023 v2.1 land cover and tree canopy, drawn on a real basemap. Carbon, transport and farmland results come from their own modules; **air-temperature and nutrient results are still illustrative placeholders**, not model output.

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
| `aoi_stockholm_municipality.geojson` | Stockholm preset: the whole municipality (detailed boundary from *Kommungränser Sverige*, 217 km² including water) |
| `aoi_kristianstad_municipality.geojson` | Kristianstad municipality boundary (detailed, Kommungränser Sverige; 1,832 km² including sea), used to check custom areas |
| `aoi_kristianstad_core.geojson` | Kristianstad preset (core): SCB urban area + 2 km buffer, united with the Helge å Ramsar site, clipped to the municipality; 180 km² |
| `grid_kristianstad.parquet` | Real 100 m grid for all of Kristianstad municipality (183,231 cells, of which 58,286 water, mostly sea), built from NMD2023 v2.1 by `build_grid.py`, with SGU soil type and field blocks added by `add_soil.py` and `add_farmland.py` |
| `grid_stockholm.parquet` | Real 100 m grid for Stockholm municipality (21,663 cells), built the same way, with SGU soil type |
| `stations_kristianstad.geojson`, `stations_stockholm.geojson` | Cleaned public-transport stations for the map, made by `add_stations.py` from OpenStreetMap |
| `make_kristianstad_core.py` | Rebuilds the core from the SCB urban-area and Naturvårdsverket Ramsar files (not stored in the repository) |
| `grid.py` | Synthetic 100 m analysis grid for the Kristianstad preset; class codes and colours (design doc §5) |
| `scenarios.py` | Rule-based scenario generator: infill, edge growth with fixed housing demand, canopy, wetlands (§5.3) |
| `kpis.py` | The eight results, out-of-range check and map layers. Carbon comes from `carbon.py`, transport from `transport.py`; **air-temperature and nutrient coefficients are still placeholders** (§7) |
| `carbon.py` | Carbon module (§6): stocks in four pools per cell, one-off transition change, change in annual net flux (CO₂, CH₄, N₂O), Monte Carlo ranges (500 draws) |
| `carbon_params.csv` | The 34 carbon parameters, each with low, central and high values and a source (IPCC Wetlands Supplement, IPCC 2006/2019, Swedish NFI and soil inventories, Nowak et al. 2013) |
| `test_carbon.py` | Unit tests for the carbon module (`python -m pytest test_carbon.py`) |
| `transport.py` | Transport module (§8.1): car km per resident from residents per km², distance to the centre and to the nearest station (Ewing & Cervero 2010 elasticities, intercept per municipality); avoided emissions of infill residents against the town-edge reference; fleet factor by electric-car share; ranges from 200 draws |
| `transport_params.csv` | Elasticities, calibration targets (Kolada/Trafikanalys car km per resident 2024: Stockholm 4,293 km, Kristianstad 6,273 km), emission factors and the fitted intercepts, each with a source |
| `farmland.py` | Farmland module (§8.2): arable and pasture block hectares built on, arable split by soil-quality level, quality-weighted loss with a low–high range, greenfield land take, and land restored to wetland reported separately as reversible; Miljöbalken 3 kap. 4 § note |
| `farmland_weights.csv` | Weights per quality level and for pasture, with low and high values; the model's own, awaiting agreement with the project team |
| `test_farmland.py` | Unit tests for the farmland module |
| `test_transport.py` | Unit tests for the transport module, including that the fit reproduces both municipal averages |
| `invest_runs.py`, `calibrate_cooling.py`, `train_lst_model.py`, `gee_ndr_inputs.js` | Phase C pipeline (not used by the app): InVEST Urban Cooling and NDR runs, cooling calibration against Landsat, the surface-temperature model and the Earth Engine export of NDR inputs (see `PIPELINE.md`) |
| `biophysical_cooling.csv`, `biophysical_ndr.csv`, `cooling_settings.json` | InVEST inputs per NMD class and run settings, with sources |
| `cooling_calibration.json`, `lst_model_metrics.json` | Calibration and model scores |
| `benchmark_invest_carbon.py` | Compares the carbon stock with the InVEST Carbon model; run where InVEST is installed (see `PIPELINE.md`) |
| `optimiser.py` | Placeholder search with Pareto front and weighted scoring (§9.5) |
| `ui.py` | Styling, results cards, legend and the Plotly map |
| `config.toml` | Streamlit theme; copy to `.streamlit/` for deployment |
| `requirements.txt` | Python dependencies of the app (Streamlit Cloud installs these) |
| `build_grid.py`, `add_soil.py`, `add_farmland.py`, `add_population.py`, `add_stations.py`, `add_lst.py`, `add_farm_quality.py` | Offline data pipeline that builds the grids; run on your own computer, not by the app. See `PIPELINE.md` |
| `requirements-pipeline.txt` | Extra dependencies for the pipeline (rasterio, scipy) |
| `PIPELINE.md` | How to rebuild the grids from NMD, SGU and Jordbruksverket data |

## Study areas

| Option | Area | Cells (100 m) |
| --- | --- | --- |
| Stockholm (whole municipality) | 217 km² | about 21,700 |
| Kristianstad (core area) | 180 km² | about 18,000 |
| Custom area | 1–50 km² on the public demo, up to 250 km² on a server | up to 5,000 or 25,000 |

Custom areas (GeoJSON, GeoPackage or zipped shapefile) must lie within Stockholm or Kristianstad municipality. Parts outside are clipped off and reported; areas entirely outside are refused. The longest side may be at most 25 km. Both municipal boundaries are the detailed versions, so no edge tolerance is applied. Set the environment variable `NBS_DEPLOYMENT=server` to use the 250 km² limit.

Municipal boundaries: Kommungränser Sverige. Urban-area boundary: SCB. Ramsar site: Naturvårdsverket. Basemap: © OpenStreetMap contributors; satellite imagery: Esri World Imagery.

## What works

- **Map and impacts:** the real grid on an OpenStreetMap or satellite basemap with an opacity control; eight map layers (land cover, residents, summer surface temperature, soil type, heat mitigation, nutrient retention, farmland from field blocks, and farmland quality in Kristianstad), a swipe slider between baseline and scenario, changed-cell outlines and cell hover details.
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
| Coefficients in `kpis.py` | Cooling and nutrients from InVEST and the surrogate (§7, §9) |
| Cooling and nutrient results | Surrogate trained on InVEST Urban Cooling and NDR runs (§7, §9) |
| `optimiser.py` random search | NSGA-II (`pymoo`) on the surrogate (§9.5) |
| Values marked [TBD] or [CONFIRM] | Validation results and licence checks (§11, §14) |

Every placeholder is isolated in one module, so each can be swapped without touching `app.py`.

## Real grids (Stockholm and Kristianstad)

`grid_stockholm.parquet` and `grid_kristianstad.parquet` each cover a whole municipality, so the presets and any custom area inside a municipality are cut from them. Each 100 m cell holds:

- the share of each NMD class group (building, paved, forest, arable, open vegetation, wetland, water, bare);
- a cell type for the map and levers: dense or low-density built-up (by building and sealed-surface share), industrial/paved, tree canopy or urban green (forest or open vegetation within 200 m of built-up cells), forest, arable, grassland, wetland, water;
- tree-canopy cover, tree height and shrub cover from the NMD object height/cover layer;
- distances to built-up cells, to water or wetland, and to the town centre.

The infill lever sets the share of new housing built by densifying low-density homes within 1 km of a rail, metro, tram or bus station (OpenStreetMap; ferries left out), nearest the station first; the rest goes to the edge. Station markers can be shown on the map. Both grids hold Landsat 8–9 summer land surface temperature (June–August 2022–2026, median and 90th percentile), which drives the heat-exposure result; scenario changes are estimated from each land-cover class's average temperature in the study area. Farmland quality in Kristianstad is a soil-based indicator from SLU's digital soil map of arable land (DSMS 2025): High (loams and medium clays), Medium (sandy loams and other clays) and Lower (sands, loamy sands, very heavy clays and organic soils), weighting lost arable land 1.0, 0.7 and 0.4. The official åkermarksklassning exists only as a 1970s map. Stockholm's few farmland hectares stay unweighted. Both grids also hold SCB's 2025 population (1 km squares spread to 100 m cells by building share, with totals, women, men, children 0–4 and people aged 65+ and 80+), used for the Residents layer and the heat-exposure result; Jordbruksverket's 2025 field blocks (share of arable, pasture, wetland and other block land per cell, and the main group), used for the farmland result and map layer, and the SGU soil type (share of peat, gyttja, clay and silt, alluvium, sand and gravel, till, bedrock, fill, water and other soils per cell, the main soil group, an organic-soil flag and the SGU survey method); new wetlands are placed on wet soils first. Rebuild a grid with `build_grid.py`, then `add_soil.py`, `add_farmland.py`, `add_population.py`, `add_stations.py`, `add_lst.py` and `add_farm_quality.py` (see `PIPELINE.md`).
