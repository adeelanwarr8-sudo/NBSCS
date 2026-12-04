"""Synthetic analysis grid for the Kristianstad preset.

This stands in for the real 100 m grid (Section 5 of the design document)
until the data pipeline delivers NMD land cover, SGU soils and farmland
quality. It produces a stylised town, the Helge å floodplain, farmland,
forest and a lake, so the interface can be built and tested end to end.
"""

from dataclasses import dataclass

import numpy as np

COLS, ROWS = 48, 30
CELL_HA = 1.0  # each 100 m cell is 1 ha

# Harmonised class codes follow the design document (Section 5.2).
DENSE, LOW, IND, GREEN, CANOPY, FOREST, ARABLE, GRASS, WET, WATER = 1, 2, 3, 5, 6, 7, 8, 9, 10, 11

CLASSES = {
    DENSE: ("Dense built-up", "#7C828C"),
    LOW: ("Low-density built-up", "#C7CBD1"),
    IND: ("Industrial", "#A2968B"),
    GREEN: ("Urban green", "#B5D6A2"),
    CANOPY: ("Tree canopy", "#4F8F5F"),
    FOREST: ("Forest", "#2C5E43"),
    ARABLE: ("Arable land", "#EAD9A2"),
    GRASS: ("Grassland", "#CFDDA6"),
    WET: ("Wetland", "#6FB3A8"),
    WATER: ("Water", "#5C93BF"),
}
CLASS_ORDER = list(CLASSES.keys())

STATION = (13, 12)  # (col, row) of the rail station
TOWN_CENTRE = (15, 14)


@dataclass(frozen=True)
class Grid:
    cls: np.ndarray      # baseline class code per cell, shape (ROWS, COLS)
    quality: np.ndarray  # arable-land quality class 1 (top) to 3
    d_centre: np.ndarray  # distance to town centre, cells
    d_river: np.ndarray   # distance to the river, cells
    d_station: np.ndarray  # distance to the station, cells
    noise: np.ndarray     # deterministic 0-1 value per cell, used for ranking ties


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
