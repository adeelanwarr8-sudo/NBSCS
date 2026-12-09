"""Rule-based scenario generator (design document, Section 5.3).

Each lever converts cells from one class to another, inside an eligibility
mask, in a fixed priority order, so the same settings always give the same map.
"""

from dataclasses import asdict, dataclass

import numpy as np

from grid import ARABLE, CANOPY, DENSE, GRASS, GREEN, IND, LOW, WATER, WET, WET_SUITABLE_SOILS, Grid

RESIDENTS_PER_CELL = 120  # new residents housed per converted cell (illustrative)
EDGE_CAPACITY_CELLS = 70  # edge cells available on the demo grid when growth is unrestricted
# Real grids: all farmland next to the built-up area (edge_candidates) is open when unrestricted.
# New residents by 2040: upper limit (= surrogate training range) and default, per municipality.
DEMAND_MAX = {"Stockholm": 150000, "Kristianstad": 25000}
DEMAND_DEFAULT = {"Stockholm": 50000, "Kristianstad": 16000}


@dataclass
class Levers:
    demand: int = 6000        # new residents to house
    infill: int = 60          # % of the housing demand built as infill
    restrict: int = 50        # % cap on edge growth
    canopy: int = 15          # % of eligible cells converted to tree canopy
    roofs: int = 20           # % of eligible roofs greened
    wetland_ha: int = 60      # ha of farmland restored to wetland
    corridor: tuple = ()      # flat cell indices drawn on the map as a green corridor (become tree canopy)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Scenario:
    cls: np.ndarray
    changed: np.ndarray
    n_infill: int
    n_edge: int
    n_canopy: int
    n_wetland: int
    unmet_residents: int
    edge_mask: np.ndarray


def _take(cls: np.ndarray, order: np.ndarray, n: int, to: int) -> np.ndarray:
    """Convert the first n cells of a flat index order and return the cells taken."""
    taken = order[: max(0, min(n, order.size))]
    flat = cls.reshape(-1)
    flat[taken] = to
    return taken


def edge_candidates(grid: Grid) -> np.ndarray:
    """Flat indices of cells open to edge growth, in the order they are taken. Also used by transport.py
    as the reference: where the same residents would live if they were not housed as infill."""
    flat_base = grid.cls.reshape(-1)
    noise = grid.noise.reshape(-1)
    if grid.real:  # farmland next to the existing built-up area, closest first
        dist = grid.d_built.reshape(-1)
        cand = np.where(np.isin(flat_base, (ARABLE, GRASS)) & (dist >= 1) & (dist <= 4))[0]
    else:
        dist = grid.d_centre.reshape(-1)
        cand = np.where(np.isin(flat_base, (ARABLE, GRASS)) & (dist >= 8) & (dist < 12))[0]
    return cand[np.lexsort((noise[cand], dist[cand]))]


def apply_levers(grid: Grid, lv: Levers) -> Scenario:
    base = grid.cls
    cls = base.copy()
    flat_base = base.reshape(-1)
    noise = grid.noise.reshape(-1)

    # 1. Fixed housing demand, split between infill and edge growth.
    demand_cells = int(np.ceil(lv.demand / RESIDENTS_PER_CELL))

    # Infill: this share of the demand is housed by densifying low-density cells, nearest the centre first.
    st = grid.d_station.reshape(-1)
    cand = np.where((flat_base == LOW) & (st < (grid.infill_radius if grid.real else 7)))[0]
    cand = cand[np.lexsort((noise[cand], st[cand]))]
    n_infill = _take(cls, cand, round(demand_cells * lv.infill / 100), DENSE).size

    # 2. The rest goes to the town edge, up to the cap set by the edge-growth restriction.
    remaining = max(0, demand_cells - n_infill)
    edge_cand = edge_candidates(grid)
    cap = round((edge_cand.size if grid.real else EDGE_CAPACITY_CELLS) * (1 - lv.restrict / 100))
    edge_taken = _take(cls, edge_cand, min(remaining, cap), LOW)
    n_edge = edge_taken.size
    unmet = (remaining - n_edge) * RESIDENTS_PER_CELL

    # 3. Tree canopy on urban green and low-density cells not already changed.
    flat = cls.reshape(-1)
    if grid.real:  # open urban green and paved cells in the town
        cand = np.where(np.isin(flat_base, (GREEN, IND)) & (flat == flat_base) & (grid.d_built.reshape(-1) <= 2))[0]
    else:
        cand = np.where(np.isin(flat_base, (GREEN, LOW)) & (flat == flat_base))[0]
    cand = cand[np.argsort(noise[cand], kind="stable")]
    n_canopy = _take(cls, cand, round(cand.size * lv.canopy / 100), CANOPY).size

    # 3b. Drawn green corridor: the chosen cells become tree canopy, except water, wetland and cells
    #     already changed by the levers above.
    if lv.corridor:
        flat = cls.reshape(-1)
        idx = np.asarray([i for i in lv.corridor if 0 <= i < flat.size], dtype=int)
        idx = idx[grid.mask.reshape(-1)[idx] & (flat[idx] == flat_base[idx]) & ~np.isin(flat_base[idx], (WATER, WET, CANOPY))]
        n_canopy += _take(cls, idx, idx.size, CANOPY).size

    # 4. Wetland restoration on floodplain farmland, closest to the river first.
    #    With the soil map loaded, wet soils (peat, gyttja, clay and silt, alluvium) come before dry ones.
    flat = cls.reshape(-1)
    dr = grid.d_river.reshape(-1)
    cand = np.where(np.isin(flat_base, (ARABLE, GRASS)) & (flat == flat_base) & (dr <= (10 if grid.real else 7)))[0]
    if grid.soil is not None:
        dry = ~np.isin(grid.soil.reshape(-1)[cand], WET_SUITABLE_SOILS)
        cand = cand[np.lexsort((noise[cand], dr[cand], dry))]
    else:
        cand = cand[np.lexsort((noise[cand], dr[cand]))]
    n_wetland = _take(cls, cand, int(lv.wetland_ha), WET).size

    edge_mask = np.zeros(base.size, dtype=bool)
    edge_mask[edge_taken] = True
    return Scenario(
        cls=cls,
        changed=cls != base,
        n_infill=n_infill,
        n_edge=n_edge,
        n_canopy=n_canopy,
        n_wetland=n_wetland,
        unmet_residents=int(unmet),
        edge_mask=edge_mask.reshape(base.shape),
    )
