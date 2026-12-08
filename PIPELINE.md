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

Data: NMD2023 v2.1 and NMD2023 object height/cover v1.0, Naturvårdsverket, CC0. Jordarter 1:25 000–1:100 000, SGU, CC0. Jordbruksblock 2025, Jordbruksverket.
