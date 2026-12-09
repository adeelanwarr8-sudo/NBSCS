# NBS-CarbonSim: data pipeline

Offline scripts that prepare the grid files the app reads. They sit in the same folder as the app but are never run by it, and they need heavier libraries, listed in `requirements-pipeline.txt` so that Streamlit Cloud does not install them.

## Build the 100 m grid from NMD

```bash
pip install -r requirements-pipeline.txt
python build_grid.py NMD_base.tif cover_5_45.tif height_5_45.tif cover_0_5_5.tif \
    aoi_kristianstad_municipality.geojson grid_kristianstad.parquet --centre 14.15667 56.02944
```

Inputs: NMD2023 v2.1 base layer and the three NMD2023 object height/cover rasters (cover 5–45 m, height 5–45 m, cover 0.5–5 m), clipped to the municipality, 10 m, SWEREF 99 TM. Clips without a coordinate-system tag are read as SWEREF 99 TM.

Output: one row per 100 m cell inside the municipality (cells at least half covered by valid NMD pixels). The app reads the Parquet file from this folder.

The crosswalk from NMD codes to the app's classes, and the cell-type rules, are at the top of `build_grid.py`. Unmapped NMD codes are reported as a warning.

## Add the SGU soil type

```bash
python add_soil.py grid_kristianstad.parquet K_GRUNDLAGER.gpkg --surface K_YTLAGER.gpkg
```

Inputs: SGU Jordarter 1:25 000–1:100 000, layers GRUNDLAGER (main soil) and, optionally, YTLAGER (thin surface layer), clipped to the municipality. The polygons are rasterised at 10 m on the grid's own cell edges and counted per 100 m cell.

Output: the same Parquet file with soil columns added: the share (%) of each soil group (`soil_peat`, `soil_gyttja`, `soil_clay`, `soil_alluvium`, `soil_sand`, `soil_till`, `soil_rock`, `soil_fill`, `soil_water`, `soil_other`, `soil_unmapped`), thin surface peat (`peat_thin`), the main group (`soil_main`), `organic` (peat + gyttja ≥ 50%) and the SGU survey method covering most of the cell (`soil_maptype`, karttyp 2–5). The grouping rules in `group_of()` were checked against every soil name in SGU's product description (version 2.1); names that match no rule are reported.

## Add the farmland field blocks

```bash
python add_farmland.py grid_kristianstad.parquet K_Jordbruksblock.gpkg
```

Input: Jordbruksverket field blocks (jordbruksblock), clipped to the municipality. Output: the share (%) of each cell in arable blocks (`farm_arable`: Åker and both Åkermark types), pasture (`farm_pasture`: Bete), wetland blocks (`farm_wetland`) and other block land (`farm_other`), and the main group (`farm_main`, where blocks cover at least half the cell).

## Add the population

```bash
python add_population.py grid_stockholm.parquet S_BEFOLKNING2025.gpkg aoi_stockholm_municipality.geojson
```

Input: SCB statistik på rutor (1 km squares, SWEREF 99 TM), with total, sex and five-year age groups, and the municipal boundary. Each square's residents are spread over its 100 m cells by building share (dense and low-density built-up cells count fully, other cells at 10%). Border squares are scaled by the share of their area inside the municipality, because they also count residents of the neighbouring municipality: for Stockholm this gives 989,489 against SCB's municipal total of 999,239 (31 December 2025). Output columns: `pop_total`, `pop_women`, `pop_men`, `pop_0_4`, `pop_65plus`, `pop_80plus` (residents per cell). The age and sex mix is assumed even within each square.

## Add the stations

```bash
python add_stations.py grid_stockholm.parquet STATIONS.geojson aoi_stockholm_municipality.geojson stations_stockholm.geojson
```

Input: an overpass-turbo GeoJSON export of rail, metro, tram and light-rail stations and bus terminals (the query is in the project notes). Ferry terminals and unnamed points are left out, and points of the same type and name within 300 m are merged. Output: `d_station_m` in the grid (metres to the nearest station) and the cleaned stations inside the municipality as GeoJSON for the map. Stations just outside the municipality are not counted.

## Add the summer surface temperature

```bash
python add_lst.py grid_stockholm.parquet Stockholm_LST_NDVIe_summer_2022_2026.tif --usgs Stockholm_LST_summer_2022_2026.tif
```

Inputs: two Earth Engine exports for June–August 2022–2026 (Landsat 8 and 9, 30 m, bands median, 90th percentile, clear count). The first computes LST from top-of-atmosphere brightness temperature with NDVI-based emissivity and has no gaps; the second is the USGS Collection 2 surface temperature, which is atmospherically corrected but missing where the ASTER emissivity dataset is missing (44% of the Stockholm box). The first is calibrated to the second with a linear fit where both exist (Kristianstad r = 0.989, Stockholm r = 0.925), then averaged to 100 m. Output columns: `lst_c`, `lst_p90_c` (°C) and `lst_n`.

## Add the farmland quality indicator (Kristianstad)

```bash
python add_farm_quality.py grid_kristianstad.parquet K_DSMS2025_LER.tif K_DSMS2025_SAND.tif K_DSMS2025_ORGANISK.tif K_DSMS2025_ORGANISK_KLASSER.tif
```

Input: DSMS 2025, SLU's digital soil map of arable land (Digitala åkermarkskartan, 20 m, CC-BY 4.0; downloaded from SGU's Lerhaltskartan page): clay, sand, organic-soil flag and organic matter. Each 20 m pixel gets a USDA texture class and a level: High (loam, silt loam, clay loam, silty clay loam, sandy clay loam), Medium (sandy loam, silt, sandy clay, silty clay, clay up to 60%), Lower (loamy sand, sand, clay over 60%, organic soils). Organic matter is not used for the level because SLU notes its predictions are quite uncertain. Output columns: `fq_high`, `fq_med`, `fq_low` (%), `fq_weight` (High 1.0, Medium 0.7, Lower 0.4), `fq_class`, `clay_pct`, `sand_pct`, `som_pct`, `organic_farm_pct`. Kristianstad: 14% High, 56% Medium, 30% Lower of mapped pixels. Cite: Piikki, K., Söderström, M. 2019, Geoderma 352, 342–350.

## Fit the car-travel function

```
python fit_vkt.py
```

Needs the finished grids (population and stations) and the municipality boundaries in the repo. For each municipality it computes car km per resident per cell from the Ewing & Cervero (2010) elasticities in `transport_params.csv` (residents per km² within about 1 km −0.04, distance to the centre +0.22, distance to the nearest station +0.05) and sets the intercept so that the resident-weighted mean equals the registered car km per resident in 2024 (Kolada U07918 × N07935, from Trafikanalys): Stockholm 4,293 km, Kristianstad 6,273 km. It writes `a_stockholm` and `a_kristianstad` back into `transport_params.csv` and prints a check:

| Municipality | Target km | Model mean | Central 10% of residents | Outer 10% of residents |
|---|---|---|---|---|
| Stockholm | 4,293 | 4,293 | 2,978 | 5,438 |
| Kristianstad | 6,273 | 6,273 | 2,923 | 9,685 |

Rerun it whenever the population, stations or elasticities change.

## Check the farmland module against a GIS overlay

```
python verify_farmland.py K_Jordbruksblock.gpkg grid_kristianstad.parquet aoi_kristianstad_core.geojson --out check_k.gpkg
python verify_farmland.py S_Jordbruksblock.gpkg grid_stockholm.parquet aoi_stockholm_municipality.geojson --out check_s.gpkg
```

Runs two scenarios (default levers, and all growth at the edge). The cells built on and the cells restored to wetland are written as 100 m squares and intersected with the original field-block polygons (dissolved per group). The hectares found this way are compared with what `farmland.py` reports from the grid. The GeoPackage holds the squares and the overlay for a check in QGIS. Result, December 2026:

| Study area | Largest difference | Built on, arable (module vs overlay) |
|---|---|---|
| Kristianstad core | 1.5% (3.64 vs 3.59 ha arable turned to wetland) | default 15.66 vs 15.62 ha; all edge 40.45 vs 40.38 ha |
| Stockholm municipality | 0.4% | default 10.87 vs 10.87 ha; all edge 29.97 vs 29.96 ha |

The small differences come from rasterising the blocks at 10 m.

## Phase C, step 7: InVEST runs and calibration

### Install InVEST

InVEST needs GDAL, so install it from conda-forge in its own environment (pip cannot build it):

```
micromamba create -p ./invest-env -c conda-forge python=3.12 natcap.invest pyproj pyarrow scikit-learn
export PROJ_DATA=./invest-env/share/proj
```

Tested with natcap.invest 3.21.0. Run `invest_runs.py` and `calibrate_cooling.py` with this environment's Python.

### Urban Cooling

```
python invest_runs.py cooling --nmd K_NMD2023bas_v2_1.tif \
    --canopy K_NMD2023_Objekt_tackning_hojdintervall_5_till_45_v1_0.tif \
    --aoi aoi_kristianstad_core.geojson --out runs/kristianstad_cooling
```

- Land cover: NMD2023 base layer at 10 m, clipped to the study area plus 1 km.
- Shade per class: measured from the NMD object layer 5–45 m inside the clipped area (cover classes read as their midpoints; buildings 0). Examples, Kristianstad: spruce forest 0.80, pine 0.64, broadleaf 0.48, clear-cut 0.29, roads 0.13, paved ground 0.05, arable 0.002.
- Kc, albedo and green-area flags: `biophysical_cooling.csv` (FAO-56 and Oke 1987; sources in the file).
- Settings: `cooling_settings.json`. ET0 is one constant, so the evapotranspiration index equals Kc. `t_ref_c` (27 °C) and `uhi_max_c` (3 °C) are judgement until set from SMHI data; they set the temperature level and spread, not the pattern.
- Runtime: about 20 s for the Kristianstad core.

### Calibrate Urban Cooling against Landsat

```
python calibrate_cooling.py --nmd ... --canopy ... --grid grid_kristianstad.parquet \
    --aoi aoi_kristianstad_core.geojson --work runs/calib
```

Runs Urban Cooling for 10 weight sets × 2 cooling distances, averages the air temperature to the 100 m grid and scores it by Spearman rank correlation with the Landsat summer surface temperature. Result, Kristianstad core (18,033 cells), in `cooling_calibration.json`:

| Weights (shade, albedo, ETI) | Cooling distance | Spearman ρ, all cells | Built-up cells |
|---|---|---|---|
| 0.6, 0.2, 0.2 (InVEST default) | 450 m | 0.00 | 0.31 |
| 0.2, 0.2, 0.6 | 450 m | 0.68 | 0.62 |
| **0.1, 0.1, 0.8 (chosen)** | **450 m** | **0.73** | **0.62** |

The chosen weights are written to `cooling_settings.json`. Check on Stockholm, which was not used for calibration (21,651 cells): ρ 0.64 with the chosen weights against 0.31 with the InVEST defaults (built-up cells 0.54 against 0.45), so the calibration carries over. Caveat: Landsat measures the surface near 10:00, when evaporation dominates; the model predicts air temperature in the afternoon. A check against SMHI air-temperature stations remains to be done.

### Land surface temperature model

```
python train_lst_model.py grid_kristianstad.parquet grid_stockholm.parquet
```

Gradient boosting on 100 m land-cover features (own cell, 300 m and 700 m neighbourhoods, distance to water and built-up land), scored by 5-fold cross-validation over 2 km spatial blocks. Writes `lst_model_<place>.joblib` (not uploaded; rerun to recreate) and `lst_model_metrics.json`:

| Place | Cells | R² | Mean error | Class averages (current app): R², mean error |
|---|---|---|---|---|
| Kristianstad | 183,231 | 0.94 | 0.95 °C | 0.83, 1.63 °C |
| Stockholm | 21,663 | 0.91 | 0.82 °C | 0.70, 1.50 °C |

### Nutrient Delivery Ratio

Inputs: run `gee_ndr_inputs.js` in the Earth Engine Code Editor (Copernicus 30 m DEM, ERA5-Land mean annual precipitation 2015–2024 as the runoff proxy, HydroBASINS level 12 watersheds), or use SMHI SVAR sub-catchments instead of HydroBASINS. Then:

```
python invest_runs.py ndr --nmd K_NMD2023bas_v2_1.tif --aoi aoi_kristianstad_core.geojson \
    --dem K_DEM_GLO30.tif --runoff K_PRECIP_ERA5L_2015_2024.tif --watersheds K_BASINS_HYBAS12.geojson \
    --out runs/kristianstad_ndr
```

Loads and retention are in `biophysical_ndr.csv`, all as measured leaching ("measured-runoff"): arable 30 kg N and 0.48 kg P per ha (SLU normal leaching), forest, mire and open land from the HaV/SMED typical concentrations × about 280 mm runoff, urban stormwater illustrative.

`invest_runs.py ndr` clips the land cover to the DEM's extent, replaces the NaN pixels that Earth Engine leaves in its exports with an explicit nodata value (otherwise InVEST's pit filling floods the whole area and every export comes out empty), runs NDR (MFD flow, flow-accumulation threshold 1,000 cells) and writes the study-area totals and per-watershed results to `ndr_baseline.json`, one entry per study area (named from the AOI file). HydroBASINS polygons must be cut to the DEM extent and kept as (Multi)Polygons.

Watersheds: SMHI SVAR 2022 sub-catchments (delavrinningsområden, from SMHI's WFS) are preferred; HydroBASINS level 12 also works. `invest_runs.py` reprojects them, cuts them to the DEM extent, keeps polygons only and numbers them.

Baseline result, Kristianstad core (16,507 ha, 30 m DEM, 45 SVAR sub-catchments, about 3 minutes the first time):

| | Export to streams | Per ha |
|---|---|---|
| Nitrogen (surface + subsurface) | 88 t per year | 5.3 kg |
| Phosphorus (surface) | 0.72 t per year | 0.04 kg |

Stockholm municipality (15,798 ha of land, 27 SVAR sub-catchments, 10 s): nitrogen 19 t per year (1.2 kg per ha), phosphorus 0.72 t per year (0.05 kg per ha). Highest per ha: Igelbäcken (2.4 kg N). Sewage treatment plants and combined-sewer overflows are not in the model; NDR covers land-based losses only.

Neither study area is validated against measurements yet: no monitoring station has its whole upstream catchment inside the modelled area. The cheaper check is SMHI's S-HYPE loads per SVAR sub-catchment (Vattenwebb, "Modelldata per område").

Per sub-catchment results, with SMHI names, are in `ndr_baseline.json`; several are named after monitoring stations (Vinnöån, Nymölla), but those stations measure much larger upstream areas (199 and 352 km²) than the local sub-catchments.

Nitrogen sits in the range expected for southern Swedish river basins once retention is taken out. Phosphorus looks low, probably because only surface transport is modelled and arable P retention is set high; to check against monitoring data before the surrogate is trained.

## Phase C, step 8: training set

```
python run_training_set.py --place kristianstad --nmd K_NMD2023bas_v2_1.tif \
    --canopy K_NMD2023_Objekt_tackning_hojdintervall_5_till_45_v1_0.tif --aoi aoi_kristianstad_core.geojson \
    --dem K_DEM_GLO30.tif --runoff K_PRECIP_ERA5L_2015_2024.tif --watersheds K_SVAR.gpkg --work runs/training --n 60
python run_training_set.py --place stockholm --nmd STOCKHOLM_NMD2023bas_v2_1.tif \
    --canopy S_NMD2023_Objekt_tackning_hojdintervall_5_till_45_v1_0.tif --aoi aoi_stockholm_municipality.geojson \
    --dem S_DEM_GLO30.tif --runoff S_PRECIP_ERA5L_2015_2024.tif --watersheds S_SVAR.gpkg --work runs/training --n 60
```

Run in the InVEST environment. Use the Stockholm NMD clipped to the detailed municipal boundary (the same files `build_grid.py` used), or part of the municipality has no land cover.

1. Runs Urban Cooling and NDR once for the baseline.
2. Measures the typical make-up of each class a scenario can create (dense and low-density built-up, tree canopy, wetland) from the baseline 10 m raster: `surrogate_templates_<place>.json`.
3. Draws 60 lever settings by Latin hypercube over the app's slider ranges (`LEVER_RANGES`), plus the baseline.
4. Places each with the app's scenario generator, writes it into the 10 m land cover (`scenario_lulc.burn`; green roofs become code 59) and runs both InVEST models; about 30 s per scenario. Results per 100 m cell go to `<work>/<place>/scen_<i>.npz`.

The script skips scenarios already done, so it can be stopped and restarted (`--max-minutes`).

## Phase C, step 9: surrogates

```
python train_surrogates.py --work runs/training --places kristianstad stockholm
```

One gradient-boosting model per study area and result (air temperature, N export, P export) learns the change per cell from the cell's land-cover make-up before and after, the change averaged over about 500 m, 1.1 km and 2.1 km, and the cell's baseline InVEST values. Cells more than about 750 m from any change keep their baseline values. Every fifth scenario is held out. Writes `surrogate_<place>.npz`, `surrogate_<place>_<target>.joblib` and `surrogate_metrics.json`; the app reads these. Scores on the held-out scenarios are in `surrogate_metrics.json` and on the Method tab.

Prediction runs single-threaded on purpose (`threadpoolctl`): on small batches it is about ten times faster than OpenMP, which keeps one scenario at about 0.1 s and an optimiser run at about 30 s.

Scores on held-out scenarios (12 per study area, December 2026):

| Study area | Result | R², result shown in the app | Mean error | R², cells |
|---|---|---|---|---|
| Kristianstad core | Air temperature where residents live | 0.99 | 0.0008 °C | 0.97 |
| | N export | 0.94 | 15 kg per year | 0.91 |
| | P export | 0.97 | 0.7 kg per year | 0.85 |
| Stockholm | Air temperature where residents live | 0.98 | 0.0012 °C | 0.98 |
| | N export | 0.94 | 36 kg per year | 0.99 |
| | P export | 0.99 | 1.5 kg per year | 0.91 |

N export is just below the 0.95 target in both areas; more training scenarios (step 8 `--n`) are the first fix.

## Phase C, step 10: full-engine runner

1. Pack the baseline inputs once: `python run_scenario_job.py --pack runs/training --inputs engine_inputs`, zip the folder as `engine_inputs.zip` (about 17 MB).
2. On GitHub, create a release with the tag `engine-inputs` and attach `engine_inputs.zip`.
3. Create a fine-grained token with *Actions: read and write* on the repository, and add to the app's secrets (Streamlit Cloud: *Settings → Secrets*):

```
[github]
token = "github_pat_..."
repo = "your-account/NBSCS"
branch = "main"
```

The app's *Full engine (InVEST)* panel then starts `.github/workflows/full_engine.yml`, which installs InVEST with micromamba (cached after the first run), runs `run_scenario_job.py` and stores `result.json` as an artifact; the app shows InVEST's results next to the surrogate's. A run takes about 5 minutes. Custom areas must lie inside the preset areas' engine inputs.

## Benchmark the carbon module against InVEST

```bash
conda create -n invest -c conda-forge python=3.12 natcap.invest pandas pyarrow geopandas
conda activate invest
python benchmark_invest_carbon.py Kristianstad
python benchmark_invest_carbon.py Stockholm
```

Writes the study area's land-cover raster and the pool table that `carbon.py` uses (`carbon.pool_table`), runs InVEST Carbon, and compares total stocks; they must agree within 0.1%. InVEST needs GDAL, so it runs on your own computer, not on Streamlit Cloud.

Data: NMD2023 v2.1 and NMD2023 object height/cover v1.0, Naturvårdsverket, CC0. Jordarter 1:25 000–1:100 000, SGU, CC0. Jordbruksblock 2025, Jordbruksverket. Statistik på rutor 2025, SCB. Stations © OpenStreetMap contributors, ODbL. Landsat 8–9, USGS/NASA. DSMS 2025, SLU, CC-BY 4.0.
