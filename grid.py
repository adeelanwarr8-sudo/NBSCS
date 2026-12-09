"""Synthetic analysis grid for the Kristianstad preset.

This stands in for the real 100 m grid (Section 5 of the design document)
until the data pipeline delivers NMD land cover, SGU soils and farmland
quality. It produces a stylised town, the Helge å floodplain, farmland,
forest and a lake, so the interface can be built and tested end to end.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

COLS, ROWS = 48, 30
CELL_HA = 1.0  # each 100 m cell is 1 ha

# Harmonised class codes follow the design document (Section 5.2).
DENSE, LOW, IND, GREEN, CANOPY, FOREST, ARABLE, GRASS, WET, WATER = 1, 2, 3, 5, 6, 7, 8, 9, 10, 11

CLASSES = {
    DENSE: ("Dense built-up", "#B2182B"),
    LOW: ("Low-density built-up", "#F4A582"),
    IND: ("Industrial", "#8A4F4A"),
    GREEN: ("Urban green", "#B5D6A2"),
    CANOPY: ("Tree canopy", "#4F8F5F"),
    FOREST: ("Forest", "#2C5E43"),
    ARABLE: ("Arable land", "#EAD9A2"),
    GRASS: ("Grassland", "#CFDDA6"),
    WET: ("Wetland", "#6FB3A8"),
    WATER: ("Water", "#5C93BF"),
}
CLASS_ORDER = list(CLASSES.keys())

# Soil groups from the SGU soil-type map (nbs_pipeline/add_soil.py); 0 = not mapped.
SOILS = {
    1: ("Peat", "#5B3A29"),
    2: ("Gyttja and organic clay", "#8E6A4F"),
    3: ("Clay and silt", "#C9A27E"),
    4: ("Alluvial sediment", "#7FA7B0"),
    5: ("Sand, gravel and stones", "#E8D28A"),
    6: ("Till", "#B9B39C"),
    7: ("Bedrock", "#D46A6A"),
    8: ("Fill", "#9A9A9A"),
    9: ("Water", "#5C93BF"),
    10: ("Other or unclassified", "#D9CFE3"),
}
WET_SUITABLE_SOILS = (1, 2, 3, 4)  # peat, gyttja, clay and silt, alluvial sediment

# Infill applies to low-density homes within this many cells (100 m) of a station: about a 10-15 minute walk.
STATION_RADIUS_CELLS = 10
# NMD pixel groups behind the frac_* columns (build_grid.py PIXEL_CLASSES)
PIXEL_GROUPS = ["building", "paved", "forest", "arable", "open_veg", "wetland", "water", "bare"]

# Residents per cell from SCB's 1 km population grid (nbs_pipeline add_population.py).
POP_GROUPS = {"pop_total": "All residents", "pop_0_4": "Children 0–4", "pop_65plus": "Aged 65+",
              "pop_80plus": "Aged 80+", "pop_women": "Women"}

# Farmland from Jordbruksverket's field blocks (nbs_pipeline/add_farmland.py); 0 = not farmland.
FARM_BLOCKS = {
    0: ("Not farmland", "#E3E6E2"),
    1: ("Arable land", "#C08A3E"),
    2: ("Pasture", "#9DBB6B"),
    3: ("Wetland block", "#4F8FA0"),
    4: ("Other block land", "#B7AFA3"),
}

STATION = (13, 12)  # (col, row) of the rail station
TOWN_CENTRE = (15, 14)


@dataclass(frozen=True)
class Grid:
    cls: np.ndarray      # baseline class code per cell; 0 = outside the study area
    quality: np.ndarray | None  # arable-land quality class 1 (top) to 3; None = not yet available
    d_centre: np.ndarray  # distance to town centre, cells
    d_river: np.ndarray   # distance to the river (real grid: to water or wetland), cells
    d_station: np.ndarray  # distance to the nearest station, cells (real grid without station data: town centre)
    noise: np.ndarray     # deterministic 0-1 value per cell, used for ranking ties
    real: bool = False
    d_built: np.ndarray | None = None  # distance to built-up cells, cells (real grid)
    canopy: np.ndarray | None = None   # tree-canopy cover, % (real grid)
    sealed: np.ndarray | None = None   # sealed share (buildings + paved), 0-1 (real grid)
    x0: float = 0.0      # SWEREF 99 TM x of the left edge (real grid)
    y0: float = 0.0      # SWEREF 99 TM y of the top edge (real grid)
    cell: float = 100.0
    source: str = "synthetic"
    infill_radius: float = 12.0  # cells from a station (or the centre) within which infill applies (real grid)
    stations: bool = False       # True when d_station comes from real station data
    soil: np.ndarray | None = None     # main soil group per cell (SOILS); None = soil map not loaded
    organic: np.ndarray | None = None  # peat + gyttja share of the cell, % (real grid with soil map)
    soil_maptype: np.ndarray | None = None  # SGU survey method per cell (karttyp 2-5; 0 = none)
    farm: np.ndarray | None = None          # main field-block group per cell (FARM_BLOCKS); None = not loaded
    farm_arable: np.ndarray | None = None   # share of the cell in arable blocks, 0-1
    farm_pasture: np.ndarray | None = None  # share of the cell in pasture blocks, 0-1
    pop: dict | None = None                 # residents per cell by group (POP_GROUPS); None = not loaded
    fq_weight: np.ndarray | None = None     # farmland loss weight per cell from the soil indicator (1.0/0.7/0.4 mix)
    fq_shares: dict | None = None           # share (0-1) of each level per cell: {1: High, 2: Medium, 3: Lower}
    lst: np.ndarray | None = None           # median summer land surface temperature, °C (Landsat 2022-2026)
    lst_p90: np.ndarray | None = None       # 90th percentile summer land surface temperature, °C
    place: str = "synthetic"                # municipality of a real grid ("stockholm", "kristianstad")
    frac: dict | None = None                # share (0-1) of each NMD pixel group per cell (build_grid.py)

    @property
    def mask(self) -> np.ndarray:
        return self.cls > 0


def _noise(c: np.ndarray, r: np.ndarray) -> np.ndarray:
    x = np.sin(c * 12.9898 + r * 78.233) * 43758.5453
    return x - np.floor(x)


def build_kristianstad() -> Grid:
    r, c = np.mgrid[0:ROWS, 0:COLS]
    h = _noise(c, r)
    river_x = 34 + np.round(2.5 * np.sin(r / 4))
    d_river = np.abs(c - river_x)
    d_centre = np.hypot(c - TOWN_CENTRE[0], (r - TOWN_CENTRE[1]) * 1.1)
    d_station = np.hypot(c - STATION[0], r - STATION[1])

    cls = np.full((ROWS, COLS), ARABLE, dtype=int)
    cls[h < 0.1] = GRASS
    cls[((c > 39) & (r < 11)) | ((c < 5) & (r > 20))] = FOREST
    flood = d_river <= 3
    cls[flood] = np.where(h[flood] < 0.45, WET, GRASS)
    suburb = d_centre < 8
    cls[suburb] = np.where(h[suburb] < 0.14, GREEN, np.where(h[suburb] < 0.2, CANOPY, LOW))
    cls[d_centre < 4] = DENSE
    cls[np.hypot(c - 23, r - 21) < 2.6] = IND
    cls[(d_river == 0) | ((c - 43) ** 2 + (r - 25) ** 2 < 10)] = WATER

    quality = np.where(c < 30, np.where(h < 0.6, 1, 2), np.where(h < 0.3, 1, np.where(h < 0.7, 2, 3)))
    return Grid(cls=cls, quality=quality, d_centre=d_centre, d_river=d_river, d_station=d_station, noise=h)


def load_real_grid(parquet_path, area_geom_3006, infill_radius: float = 12.0) -> Grid:
    """Cut the municipality-wide grid (built by nbs_pipeline/build_grid.py) to a study area."""
    import pandas as pd
    import shapely

    df = pd.read_parquet(parquet_path)
    inside = shapely.contains_xy(area_geom_3006, df["x"].to_numpy(), df["y"].to_numpy())
    sub = df[inside & (df["cls"] > 0)]
    r0, c0 = int(sub["row"].min()), int(sub["col"].min())
    nr, nc = int(sub["row"].max()) - r0 + 1, int(sub["col"].max()) - c0 + 1
    rr, cc = sub["row"].to_numpy() - r0, sub["col"].to_numpy() - c0

    def arr(col, fill, scale=1.0):
        a = np.full((nr, nc), fill, dtype=float)
        a[rr, cc] = sub[col].to_numpy() / scale
        return a

    cls = np.zeros((nr, nc), dtype=int)
    cls[rr, cc] = sub["cls"].to_numpy()
    first = sub.iloc[0]
    x_left = first["x"] - (first["col"] - c0) * 100 - 50
    y_top = first["y"] + (first["row"] - r0) * 100 + 50
    r_abs, c_abs = np.mgrid[r0:r0 + nr, c0:c0 + nc]
    d_centre = arr("d_centre_m", 1e9, 100)
    has_soil = "soil_main" in sub.columns
    soil = organic = maptype = None
    source = "NMD2023 v2.1 (Naturvårdsverket)"
    if has_soil:
        soil = np.zeros((nr, nc), dtype=int)
        soil[rr, cc] = sub["soil_main"].to_numpy()
        organic = np.zeros((nr, nc))
        organic[rr, cc] = sub["soil_peat"].to_numpy() + sub["soil_gyttja"].to_numpy()
        if "soil_maptype" in sub.columns:
            maptype = np.zeros((nr, nc), dtype=int)
            maptype[rr, cc] = sub["soil_maptype"].to_numpy()
        source += " and SGU soil map"
    farm = farm_arable = farm_pasture = None
    if "farm_main" in sub.columns:
        farm = np.zeros((nr, nc), dtype=int)
        farm[rr, cc] = sub["farm_main"].to_numpy()
        farm_arable = np.zeros((nr, nc))
        farm_arable[rr, cc] = sub["farm_arable"].to_numpy() / 100
        farm_pasture = np.zeros((nr, nc))
        farm_pasture[rr, cc] = sub["farm_pasture"].to_numpy() / 100
        source += " and Jordbruksverket field blocks"
    quality = fq_weight = fq_shares = None
    if "fq_class" in sub.columns:
        quality = np.zeros((nr, nc), dtype=int)
        quality[rr, cc] = sub["fq_class"].to_numpy()
        fq_weight = arr("fq_weight", np.nan)
        fq_shares = {k: arr(col, 0.0) / 100 for k, col in ((1, "fq_high"), (2, "fq_med"), (3, "fq_low"))}
        source += " and SLU soil map of arable land"
    lst = lst_p90 = None
    if "lst_c" in sub.columns:
        lst = arr("lst_c", np.nan)
        lst_p90 = arr("lst_p90_c", np.nan)
        source += " and Landsat summer surface temperature"
    stations = "d_station_m" in sub.columns
    d_station = arr("d_station_m", 1e9, 100) if stations else d_centre
    if stations:
        infill_radius = STATION_RADIUS_CELLS
        source += " and OpenStreetMap stations"
    pop = None
    if "pop_total" in sub.columns:
        pop = {}
        for key in POP_GROUPS:
            a = np.zeros((nr, nc))
            a[rr, cc] = sub[key].to_numpy()
            pop[key] = a
        source += " and SCB population 2025"
    return Grid(cls=cls, quality=quality, d_centre=d_centre, d_river=arr("d_water_m", 1e9, 100),
                d_station=d_station, noise=_noise(c_abs, r_abs), real=True,
                d_built=arr("d_built_m", 1e9, 100), canopy=arr("canopy_pct", np.nan),
                sealed=arr("frac_building", 0.0) + arr("frac_paved", 0.0),
                x0=float(x_left), y0=float(y_top), source=source,
                infill_radius=infill_radius, soil=soil, organic=organic,
                soil_maptype=maptype, farm=farm, farm_arable=farm_arable, farm_pasture=farm_pasture,
                pop=pop, stations=stations, lst=lst, lst_p90=lst_p90,
                fq_weight=fq_weight, fq_shares=fq_shares,
                place=Path(parquet_path).stem.replace("grid_", ""),
                frac={g: arr(f"frac_{g}", 0.0) for g in PIXEL_GROUPS if f"frac_{g}" in sub.columns})
