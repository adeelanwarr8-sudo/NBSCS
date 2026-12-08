"""Carbon module (design document, Section 6).

Reports three things separately:
  - the carbon stock of the study area (t C), in four pools: above-ground and below-ground biomass,
    dead organic matter and soil;
  - the one-off transition change from converting land (t CO2), counted at conversion for biomass losses
    and over the accounting period for soil changes;
  - the change in the annual net flux (t CO2e per year): ongoing rates (tree growth, forest removals,
    drained organic soils, wetland methane) plus the transition spread over the accounting period T.

All parameters come from carbon_params.csv (low, central, high and a source for each). Uncertainty
ranges come from a Monte Carlo draw of every parameter from a triangular distribution.

Method notes:
  - Stocks follow the InVEST Carbon logic (pools per land-cover class, summed over cells), extended
    with per-cell tree canopy, sealed share and organic-soil share from the grid.
  - Biomass losses are immediate (IPCC Tier 1: biomass cleared on conversion). Tree biomass gains come
    through growth rates, not as an instant stock, so new trees are not credited with mature carbon.
  - Mineral soil carbon on conversion follows IPCC relative stock change factors:
    SOC_new = SOC_old x F_new / F_old, reached over 20 years. Newly built land loses carbon on its sealed
    share and is credited no lawn gain (topsoil is disturbed in construction); planted canopy leaves the
    soil factor unchanged; new wetlands on arable soil rise from FLU 0.70 to 0.80.
  - Organic soils (peat, gyttja) have no Tier 1 stock method: their effect enters through emission
    factors for drained, rewetted and wet conditions (IPCC 2013 Wetlands Supplement).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from grid import ARABLE, CANOPY, DENSE, FOREST, GRASS, GREEN, IND, LOW, WATER, WET, Grid

HERE = Path(__file__).resolve().parent
PARAMS_CSV = HERE / "carbon_params.csv"
C_TO_CO2 = 44 / 12
N2ON_TO_N2O = 44 / 28
CH4C_TO_CH4 = 16 / 12

BUILT = (DENSE, LOW, IND)
TURF = (GREEN, CANOPY)

# Used only where the grid has no per-cell data (the synthetic demo grid).
DEFAULT_CANOPY = {DENSE: 0.05, LOW: 0.20, IND: 0.05, GREEN: 0.25, CANOPY: 0.70, ARABLE: 0.0,
                  GRASS: 0.02, WET: 0.05, FOREST: 0.80, WATER: 0.0}
DEFAULT_SEALED = {DENSE: 0.80, LOW: 0.40, IND: 0.85}


@lru_cache(maxsize=1)
def load_params() -> dict:
    """{key: {"low", "central", "high", "unit", "source", ...}} from carbon_params.csv."""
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
    """n parameter sets, each parameter from a triangular(low, central, high) distribution."""
    ps = load_params()
    cols = {}
    for k, v in ps.items():
        lo, c, hi = sorted((v["low"], v["central"], v["high"]))
        cols[k] = rng.triangular(lo, c, hi, n) if hi > lo else np.full(n, c)
    return [{k: float(cols[k][i]) for k in ps} for i in range(n)]


def gwp(p: dict, which: str) -> tuple[float, float]:
    s = "ar6" if which == "AR6" else "ar5"
    return p[f"gwp_ch4_{s}"], p[f"gwp_n2o_{s}"]


# ---------------------------------------------------------------- per-cell attributes

def cell_attributes(grid: Grid):
    """Tree canopy share, sealed share and organic-soil share per cell (0-1)."""
    cls = grid.cls
    if grid.canopy is not None:
        canopy = np.clip(np.nan_to_num(grid.canopy / 100.0), 0, 1)
    else:
        canopy = np.vectorize(lambda c: DEFAULT_CANOPY.get(int(c), 0.0))(cls)
    sealed = getattr(grid, "sealed", None)
    if sealed is None:
        sealed = np.vectorize(lambda c: DEFAULT_SEALED.get(int(c), 0.0))(cls)
    else:
        sealed = np.clip(np.nan_to_num(sealed), 0, 1)
    organic = (np.clip(np.nan_to_num(grid.organic / 100.0), 0, 1) if grid.organic is not None
               else np.zeros(cls.shape))
    return canopy, sealed, organic


def class_means(grid: Grid, values: np.ndarray) -> dict:
    """Study-area mean of a per-cell value for each class (used for cells that change class)."""
    out = {}
    for c in np.unique(grid.cls[grid.mask]):
        sel = grid.mask & (grid.cls == c)
        out[int(c)] = float(np.mean(values[sel])) if sel.any() else 0.0
    return out


# ---------------------------------------------------------------- pools and rates

def soc_factor(cls, sealed, p, f_prev=None):
    """Relative mineral soil carbon factor F (SOC = SOCref x F) for each cell.

    Built-up cells: the sealed part keeps f_sealed times the previous factor, the unsealed part is
    turf (improved grassland). f_prev is the factor before conversion (1.0 for existing built land)."""
    socref = p["cropland_soc_mineral"] / p["flu_cropland"]
    f_prev = np.ones(cls.shape) if f_prev is None else f_prev
    F = np.select(
        [cls == ARABLE, cls == GRASS, cls == WET, np.isin(cls, TURF), cls == FOREST, np.isin(cls, BUILT)],
        [p["flu_cropland"], 1.0, 1.0, p["fmg_turf"], p["forest_soc_mineral"] / socref,
         sealed * p["f_sealed"] * f_prev + (1 - sealed) * p["fmg_turf"]],
        default=0.0)
    return F, socref


def pools(cls, canopy, sealed, organic, p, soc_mineral=None):
    """Carbon pools per cell, t C per ha: dict of agb, bgb, dom, soil."""
    is_forest = cls == FOREST
    tree = np.where(is_forest, p["forest_tree_biomass"], canopy * p["urban_tree_storage"])
    root = np.where(is_forest, p["forest_root_share"], 0.2)          # Nowak's whole-tree values include roots
    herb = np.select([cls == ARABLE, np.isin(cls, (GRASS, WET))],
                     [p["cropland_biomass"], p["grassland_biomass"]], default=0.0)
    if soc_mineral is None:
        F, socref = soc_factor(cls, sealed, p)
        soc_mineral = np.where(cls == FOREST, p["forest_soc_mineral"],
                               np.where(cls == ARABLE, p["cropland_soc_mineral"], socref * F))
    soil = np.where(cls == WATER, 0.0, (1 - organic) * soc_mineral + organic * p["organic_soc"])
    return {"agb": tree * (1 - root) + herb, "bgb": tree * root,
            "dom": np.where(is_forest, p["forest_dom"], 0.0), "soil": soil}


def ongoing_rate(cls, canopy, organic, p, gwp_set="AR5"):
    """Ongoing net flux per cell, t CO2e per ha per year (positive = emission)."""
    g_ch4, g_n2o = gwp(p, gwp_set)
    ch4 = lambda kg: kg / 1000 * g_ch4
    n2o = lambda kg_n: kg_n * N2ON_TO_N2O / 1000 * g_n2o
    trees = np.where(cls == FOREST, -p["forest_net_removal"],
                     -canopy * p["urban_tree_growth"] * C_TO_CO2)
    mineral = np.where(cls == WET, ch4(p["wet_mineral_ch4"]), 0.0)
    crop = ((p["os_crop_co2"] + p["os_doc_drained"]) * C_TO_CO2 + ch4(p["os_ditch_ch4"])
            + n2o(p["os_crop_n2o"]))
    grass = ((p["os_grass_co2"] + p["os_doc_drained"]) * C_TO_CO2
             + ch4(p["os_grass_ch4"] + p["os_ditch_ch4"]) + n2o(p["os_grass_n2o"]))
    forest = p["os_forest_drained_share"] * ((p["os_forest_co2"] + p["os_doc_drained"]) * C_TO_CO2
                                             + ch4(p["os_forest_ch4"]) + n2o(p["os_forest_n2o"]))
    wet = ((p["os_rewet_co2"] + p["os_rewet_doc"]) * C_TO_CO2 + ch4(p["os_rewet_ch4"] * CH4C_TO_CH4))
    org = np.select([cls == ARABLE, np.isin(cls, (GRASS, GREEN, CANOPY) + BUILT), cls == FOREST, cls == WET],
                    [crop, grass, forest, wet], default=0.0)
    return np.where(cls == WATER, 0.0, trees + (1 - organic) * mineral + organic * org)


# ---------------------------------------------------------------- scenario accounting

@dataclass
class CarbonResult:
    stock_base_tc: float          # study-area stock, t C
    stock_change_tco2: float      # one-off transition (stock gain positive), t CO2
    flux_change: float            # change in annual net flux, t CO2e per year (positive = more emission)
    ongoing_change: float         # of which: change in ongoing rates, t CO2e per year
    biomass_change_tco2: float    # transition part from biomass and dead organic matter
    soil_change_tco2: float       # transition part from mineral soil
    pools_base_tc: dict           # study-area stock by pool, t C


def _scenario_cells(grid: Grid, scen_cls: np.ndarray):
    canopy, sealed, organic = cell_attributes(grid)
    changed = grid.mask & (scen_cls != grid.cls)
    can_mean, seal_mean = class_means(grid, canopy), class_means(grid, sealed)
    new_cls = scen_cls[changed]
    c_old, s_old, o = canopy[changed], sealed[changed], organic[changed]
    c_new = np.array([can_mean.get(int(k), DEFAULT_CANOPY.get(int(k), 0.0)) for k in new_cls])
    s_new = np.array([seal_mean.get(int(k), DEFAULT_SEALED.get(int(k), 0.0)) for k in new_cls])
    # Densifying built land (infill) does not add trees: keep at most the cell's existing canopy.
    infill = np.isin(grid.cls[changed], BUILT) & np.isin(new_cls, BUILT)
    c_new = np.where(infill, np.minimum(c_new, c_old), c_new)
    s_new = np.where(infill, np.maximum(s_new, s_old), s_new)
    return canopy, sealed, organic, changed, grid.cls[changed], new_cls, c_old, c_new, s_old, s_new, o


def evaluate(grid: Grid, scen_cls: np.ndarray, period_years: int = 20, gwp_set: str = "AR5",
             p: dict | None = None, _cells=None) -> CarbonResult:
    p = p or central()
    canopy, sealed, organic, changed, old_cls, new_cls, c_old, c_new, s_old, s_new, o = (
        _cells or _scenario_cells(grid, scen_cls))
    m = grid.mask
    base = pools(grid.cls[m], canopy[m], sealed[m], organic[m], p)
    pools_base = {k: float(v.sum()) for k, v in base.items()}

    if old_cls.size == 0:
        return CarbonResult(sum(pools_base.values()), 0.0, 0.0, 0.0, 0.0, 0.0, pools_base)

    # Mineral soil: relative factors from the old to the new class.
    F_old, socref = soc_factor(old_cls, s_old, p)
    prev = np.where(np.isin(old_cls, BUILT), 1.0, F_old)
    F_new, _ = soc_factor(new_cls, s_new, p, f_prev=prev)
    # Newly built land: the sealed share drops to f_sealed x the previous factor; no gain is credited
    # for new lawns on the unsealed share, because construction strips and disturbs the topsoil.
    newly_built = np.isin(new_cls, BUILT) & ~np.isin(old_cls, BUILT)
    F_new = np.where(newly_built, s_new * p["f_sealed"] * F_old + (1 - s_new) * F_old, F_new)
    # Planted tree canopy: trees go into existing ground, so the soil factor stays as it was.
    F_new = np.where(new_cls == CANOPY, F_old, F_new)
    # New wetland: arable soil rises from FLU 0.70 to 0.80 (IPCC Wetlands Supplement Table 5.3);
    # grassland soil (already at the reference level) stays where it is.
    wet_new = new_cls == WET
    F_new = np.where(wet_new & (old_cls == ARABLE), p["flu_wetland_new"], np.where(wet_new, F_old, F_new))
    soc_old = pools(old_cls, c_old, s_old, np.zeros_like(o), p)["soil"]
    soc_new = soc_old * np.divide(F_new, F_old, out=np.ones_like(F_new), where=F_old > 0)

    old = pools(old_cls, c_old, s_old, o, p, soc_mineral=soc_old)
    # Trees: losses at once; gains only through growth (new trees are not credited with mature carbon).
    c_now = np.minimum(c_new, c_old)
    new = pools(new_cls, c_now, s_new, o, p, soc_mineral=soc_new)
    d_bio = (new["agb"] + new["bgb"] + new["dom"]) - (old["agb"] + old["bgb"] + old["dom"])
    d_soil = (1 - o) * (soc_new - soc_old)
    stock_change = float((d_bio.sum() + d_soil.sum()) * C_TO_CO2)

    r_old = ongoing_rate(old_cls, c_old, o, p, gwp_set)
    r_new = ongoing_rate(new_cls, c_new, o, p, gwp_set)
    ongoing = float((r_new - r_old).sum())
    flux = ongoing - stock_change / period_years
    return CarbonResult(sum(pools_base.values()), stock_change, flux, ongoing,
                        float(d_bio.sum() * C_TO_CO2), float(d_soil.sum() * C_TO_CO2), pools_base)


_UNC_CACHE: dict = {}


def uncertainty(grid: Grid, scen_cls: np.ndarray, period_years: int = 20, gwp_set: str = "AR5",
                n: int = 500, seed: int = 7) -> dict:
    """5th and 95th percentiles of the stock change and flux change over n parameter draws.
    Cached per scenario, since the app reruns often with the same levers."""
    changed = np.flatnonzero(grid.mask & (scen_cls != grid.cls))
    key = (id(grid), changed.tobytes(), scen_cls.ravel()[changed].tobytes(), period_years, gwp_set, n, seed)
    if key in _UNC_CACHE:
        return _UNC_CACHE[key]
    if len(_UNC_CACHE) > 64:
        _UNC_CACHE.clear()
    cells = _scenario_cells(grid, scen_cls)
    rs = [evaluate(grid, scen_cls, period_years, gwp_set, p, _cells=cells)
          for p in draw(np.random.default_rng(seed), n)]
    st = np.array([r.stock_change_tco2 for r in rs])
    fl = np.array([r.flux_change for r in rs])
    out = {"stock": (float(np.percentile(st, 5)), float(np.percentile(st, 95))),
           "flux": (float(np.percentile(fl, 5)), float(np.percentile(fl, 95)))}
    _UNC_CACHE[key] = out
    return out


def pool_table(grid: Grid, p: dict | None = None) -> list[dict]:
    """Study-area mean pools (t C/ha) per land-cover class, in the InVEST Carbon biophysical-table
    layout (lucode, c_above, c_below, c_dead, c_soil). Means use each cell's own canopy, sealed and
    organic shares, so InVEST's class-based total equals this module's cell-based total."""
    p = p or central()
    canopy, sealed, organic = cell_attributes(grid)
    rows = []
    for c in np.unique(grid.cls[grid.mask]):
        sel = grid.mask & (grid.cls == c)
        pl = pools(grid.cls[sel], canopy[sel], sealed[sel], organic[sel], p)
        rows.append({"lucode": int(c), "c_above": float(pl["agb"].mean()), "c_below": float(pl["bgb"].mean()),
                     "c_dead": float(pl["dom"].mean()), "c_soil": float(pl["soil"].mean()),
                     "cells": int(sel.sum())})
    return rows
