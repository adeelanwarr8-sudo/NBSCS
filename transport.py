"""Avoided transport emissions (design document, Section 8.1). A proxy, not a transport model.

Car kilometres per resident per year in a cell follow a log-linear function of three built-environment
measures, with elasticities from the Ewing & Cervero (2010) meta-analysis:

    VKT_c = exp(a_m) * (rho_c / 1000) ** e_density * dc_c ** e_dist_centre * ds_c ** e_dist_station

    rho_c  residents per km² in the ~1 km square around the cell (SCB population, 2025)
    dc_c   distance to the town centre, km
    ds_c   distance to the nearest rail, metro, tram or bus station, km

The intercept a_m is fitted per municipality by fit_vkt.py so that the resident-weighted mean over the
whole municipality equals its registered car kilometres per resident (Trafikanalys via Kolada, 2024).

Emissions of new residents = residents x VKT x fleet emission factor, where the factor mixes non-electric
and electric cars by the electric-car share slider. Avoided emissions = the same residents housed at the
town edge (the next edge-growth cells, scenarios.edge_candidates) minus housed as infill.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from grid import DENSE, IND, LOW, Grid

PARAMS_CSV = Path(__file__).with_name("transport_params.csv")
NEW_RESIDENTS_PER_CELL = 120  # same as scenarios.RESIDENTS_PER_CELL
RHO_REF = 1000.0              # residents per km² where the density term equals 1

# Residents per km² used when a grid has no population layer (synthetic demo grid).
CLASS_DENSITY = {DENSE: 8000.0, LOW: 2500.0, IND: 200.0}


def load_params() -> dict:
    out = {}
    with open(PARAMS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k in ("low", "central", "high"):
                row[k] = float(row[k])
            out[row["key"]] = row
    return out


def central() -> dict:
    return {k: v["central"] for k, v in load_params().items()}


def draw(rng: np.random.Generator, n: int) -> list[dict]:
    ps = load_params()
    cols = {}
    for k, v in ps.items():
        lo, c, hi = sorted((v["low"], v["central"], v["high"]))
        cols[k] = rng.triangular(lo, c, hi, n) if hi > lo else np.full(n, c)
    return [{k: float(cols[k][i]) for k in ps} for i in range(n)]


def residents(grid: Grid) -> np.ndarray:
    """Residents per cell; a class-based stand-in on grids without population data."""
    if grid.pop is not None:
        return np.asarray(grid.pop["pop_total"], dtype=float)
    out = np.zeros(grid.cls.shape)
    for c, d in CLASS_DENSITY.items():
        out[grid.cls == c] = d / 100.0
    return out


def density(pop: np.ndarray, p: dict) -> np.ndarray:
    """Residents per km² in the window around each cell (outside the study area counts as empty)."""
    w = int(p["density_window_cells"])
    return uniform_filter(pop.astype(float), size=w, mode="constant") * 100.0


def shape(rho: np.ndarray, dc_km: np.ndarray, ds_km: np.ndarray, p: dict) -> np.ndarray:
    """VKT per resident divided by exp(a)."""
    rho = np.maximum(rho, p["density_floor"]) / RHO_REF
    f = p["dist_floor_km"]
    return (rho ** p["e_density"] * np.maximum(dc_km, f) ** p["e_dist_centre"]
            * np.maximum(ds_km, f) ** p["e_dist_station"])


def distances_km(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    cell_km = grid.cell / 1000.0
    dc = np.minimum(grid.d_centre, 1e5) * cell_km
    ds = np.minimum(grid.d_station, 1e5) * cell_km
    return dc, ds


def fit_intercept(grid: Grid, target_km: float, p: dict | None = None) -> float:
    """a such that the resident-weighted mean VKT over the grid equals target_km."""
    p = p or central()
    pop = residents(grid) * grid.mask
    x = shape(density(pop, p), *distances_km(grid), p)
    return float(np.log(target_km) - np.log((pop * x).sum() / pop.sum()))


def intercept(grid: Grid, p: dict) -> float:
    key = f"a_{grid.place}"
    if key in p and p[key] != 0.0:
        return p[key]
    # Synthetic grid, or a municipality not yet fitted: calibrate on the grid itself (Kristianstad target).
    target = p.get(f"residents_per_car_km_{grid.place}", p["residents_per_car_km_kristianstad"])
    return fit_intercept(grid, target, p)


@dataclass
class TransportResult:
    avoided_t: float            # tCO₂e per year: edge reference minus infill
    infill_residents: int
    vkt_infill: float           # car km per new resident per year, infill cells
    vkt_edge: float             # car km per new resident per year, edge reference cells
    vkt_area_mean: float        # resident-weighted mean of existing residents in the study area
    ef_kg_km: float             # fleet emission factor at the chosen electric-car share
    edge_ref_cells: int


def _cells(grid: Grid, scen_cls: np.ndarray, n_infill: int):
    from scenarios import edge_candidates
    inf = np.flatnonzero((grid.cls == LOW).ravel() & (scen_cls == DENSE).ravel())
    if n_infill and inf.size > n_infill:
        inf = inf[:n_infill]
    ref = edge_candidates(grid)[: inf.size]
    return inf, ref


def evaluate(grid: Grid, scen_cls: np.ndarray, ev_share: float, p: dict | None = None,
             _cells_cache=None, _level: float | None = None) -> TransportResult:
    """ev_share in %, as on the slider. _level: resident-weighted mean VKT the intercept must give in
    the study area (used by uncertainty() so draws vary the gradient, not the calibrated level)."""
    p = p or central()
    inf, ref = _cells_cache if _cells_cache is not None else _cells(grid, scen_cls, 0)
    pop0 = residents(grid) * grid.mask
    dc, ds = distances_km(grid)
    x0 = shape(density(pop0, p), dc, ds, p)
    if _level is None:
        a = intercept(grid, p)
    else:
        a = float(np.log(_level) - np.log((pop0 * x0).sum() / max(pop0.sum(), 1e-9)))
    k = np.exp(a)
    area_mean = float(k * (pop0 * x0).sum() / max(pop0.sum(), 1e-9))

    def new_vkt(cells):
        if cells.size == 0:
            return 0.0
        pop1 = pop0.copy().ravel()
        pop1[cells] += NEW_RESIDENTS_PER_CELL
        x1 = shape(density(pop1.reshape(pop0.shape), p), dc, ds, p).ravel()
        return float(k * x1[cells].mean())

    v_inf, v_ref = new_vkt(inf), new_vkt(ref)
    ev = min(max(ev_share, 0.0), 100.0) / 100.0
    ef = (1 - ev) * p["ef_ice"] + ev * p["ef_ev"]
    n_res = int(inf.size * NEW_RESIDENTS_PER_CELL)
    avoided = n_res * (v_ref - v_inf) * ef / 1000.0 if ref.size else 0.0
    return TransportResult(avoided, n_res, v_inf, v_ref, area_mean, ef, int(ref.size))


_UNC_CACHE: dict = {}


def uncertainty(grid: Grid, scen_cls: np.ndarray, ev_share: float, n: int = 200, seed: int = 11):
    """5th-95th percentile of avoided emissions over elasticity and emission-factor draws. The level
    (study-area mean VKT) stays at the calibrated value; the draws change how it varies across cells."""
    cells = _cells(grid, scen_cls, 0)
    key = (id(grid), cells[0].tobytes(), ev_share, n, seed)
    if key in _UNC_CACHE:
        return _UNC_CACHE[key]
    if len(_UNC_CACHE) > 64:
        _UNC_CACHE.clear()
    level = evaluate(grid, scen_cls, ev_share, _cells_cache=cells).vkt_area_mean
    vals = np.array([evaluate(grid, scen_cls, ev_share, q, _cells_cache=cells, _level=level).avoided_t
                     for q in draw(np.random.default_rng(seed), n)])
    out = (float(np.percentile(vals, 5)), float(np.percentile(vals, 95)))
    _UNC_CACHE[key] = out
    return out
