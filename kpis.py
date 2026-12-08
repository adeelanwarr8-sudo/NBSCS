"""Results (KPIs) and map layers.

Carbon results come from carbon.py (cited parameters in carbon_params.csv), avoided transport emissions
from transport.py (transport_params.csv, calibrated by fit_vkt.py) and farmland results from the field
blocks and soil indicator. The cooling-air and nutrient coefficients here are still ILLUSTRATIVE
placeholders until InVEST and the trained surrogate replace them (design document, Sections 7 and 9).
"""

from dataclasses import dataclass

import numpy as np

import carbon
import transport
from grid import ARABLE, CANOPY, DENSE, FOREST, GRASS, GREEN, IND, LOW, WATER, WET, Grid
from scenarios import RESIDENTS_PER_CELL, Levers, Scenario

# Training range of the surrogate (Section 9.2). Outside it, the app warns.
TRAINING_RANGE = {"canopy": 30, "wetland_ha": 120, "roofs": 50}

QUALITY_WEIGHT = {1: 1.0, 2: 0.7, 3: 0.4}


@dataclass
class Accounting:
    period_years: int = 20
    gwp: str = "AR5"
    ev_share: int = 60


@dataclass
class Kpi:
    key: str
    title: str
    central: float
    low: float
    high: float
    unit: str
    module: str
    method: str            # "Exact" or "Emulated"
    lower_is_better: bool
    decimals: int = 0
    note: str = ""


def _band(v: float, lo: float, hi: float) -> tuple[float, float]:
    a, b = v * lo, v * hi
    return (min(a, b), max(a, b))


def compute_kpis(grid: Grid, sc: Scenario, lv: Levers, acc: Accounting, ranges: bool = True) -> list[Kpi]:
    """ranges=False skips the carbon Monte Carlo (used by the optimiser, which only needs central values)."""
    n_can, n_wet, n_edge, n_inf = sc.n_canopy, sc.n_wetland, sc.n_edge, sc.n_infill

    # Carbon (Section 6): carbon.py with cited parameters; ranges from a Monte Carlo over all parameters.
    cr = carbon.evaluate(grid, sc.cls, acc.period_years, acc.gwp)
    stock, flux = cr.stock_change_tco2, cr.flux_change
    if ranges:
        unc = carbon.uncertainty(grid, sc.cls, acc.period_years, acc.gwp)
    else:
        unc = {"stock": (stock, stock), "flux": (flux, flux)}
    stock_note = (f"Biomass {fmt(cr.biomass_change_tco2)}, mineral soil {fmt(cr.soil_change_tco2)} tCO₂ "
                  f"(soil change over 20 years). Study-area stock {cr.stock_base_tc / 1e6:,.2f} Mt C. "
                  "Range: 5th–95th percentile over parameter uncertainty")
    flux_note = (f"Ongoing rates {fmt(cr.ongoing_change)} tCO₂e per year (tree growth, peat, wetland methane), "
                 f"plus the stock change spread over {acc.period_years} years. GWP {acc.gwp}")

    # Avoided transport (Section 8.1): calibrated car-km function, fleet factor at the electric-car share.
    tr = transport.evaluate(grid, sc.cls, acc.ev_share)
    avoided = tr.avoided_t
    tr_rng = transport.uncertainty(grid, sc.cls, acc.ev_share) if ranges else (avoided, avoided)
    if tr.infill_residents:
        tr_note = (f"{tr.infill_residents:,} infill residents drive about {tr.vkt_infill:,.0f} km per year each, "
                   f"against {tr.vkt_edge:,.0f} km at the town edge (study-area mean {tr.vkt_area_mean:,.0f}). "
                   f"Fleet factor {tr.ef_kg_km * 1000:.0f} g CO₂ per km at {acc.ev_share}% electric. "
                   "Proxy: Ewing & Cervero elasticities, calibrated to registered car km per resident (2024)")
        if tr.edge_ref_cells * transport.NEW_RESIDENTS_PER_CELL < tr.infill_residents:
            tr_note += ". Fewer edge cells than infill cells: reference uses those available"
    else:
        tr_note = "No infill in this scenario, so nothing is avoided"

    # Cooling and nutrients (Section 7), emulated in the real tool.
    urban_cells = max(int(np.isin(grid.cls, (DENSE, LOW, IND, GREEN, CANOPY)).sum()), 1)
    cool = -(n_can / urban_cells * 1.5 + lv.roofs * 0.004 + n_wet / max(int(grid.mask.sum()), 1) * 0.3)
    hot = -(n_can * 15 + lv.roofs * 12)
    hot_note = ""
    if grid.pop is not None:
        hot, hot_note = heat_exposure(grid, sc, lv)
    n_exp = -n_wet * 35.0
    p_exp = phosphorus_export(sc)

    # Farmland (Section 8.2).
    base_on_edge = grid.cls[sc.edge_mask]
    wet_new = (sc.cls == WET) & (grid.cls != WET)
    if grid.farm is not None and grid.fq_weight is not None:
        # Field blocks and the soil-based quality indicator: arable hectares weigh High 1.0, Medium 0.7,
        # Lower 0.4 (cells without soil data 0.7); pasture 0.3.
        e = sc.edge_mask
        ar, pa = grid.farm_arable[e], grid.farm_pasture[e]
        w = np.nan_to_num(grid.fq_weight[e], nan=0.7)
        q_loss = float((ar * w).sum() + 0.3 * pa.sum())
        hi, me, lo = (float((ar * grid.fq_shares[k][e]).sum()) for k in (1, 2, 3))
        ar_w = grid.farm_arable[wet_new].sum()
        q_note = (f"Arable land built on: {ar.sum():.0f} ha (High {hi:.0f}, Medium {me:.0f}, Lower {lo:.0f}); "
                  f"pasture {pa.sum():.0f} ha. Wetlands take a further {ar_w:.0f} ha arable. "
                  "Soil-based quality indicator (SLU), not the official classification")
    elif grid.farm is not None and grid.quality is None:
        # Field blocks loaded, quality classes not yet: arable hectares weigh 1.0, pasture 0.3.
        ar, pa = grid.farm_arable[sc.edge_mask].sum(), grid.farm_pasture[sc.edge_mask].sum()
        q_loss = float(ar + 0.3 * pa)
        ar_w, pa_w = grid.farm_arable[wet_new].sum(), grid.farm_pasture[wet_new].sum()
        q_note = (f"Field blocks: {ar:.0f} ha arable and {pa:.0f} ha pasture built on; wetlands take a further "
                  f"{ar_w:.0f} ha arable and {pa_w:.0f} ha pasture. Quality classes pending")
    elif grid.quality is None:  # quality classes not yet loaded: every arable hectare weighs 1.0
        q_loss = float(sum(1.0 if b == ARABLE else 0.3 for b in base_on_edge))
        q_note = "Unweighted: quality classes pending"
    else:
        q = grid.quality[sc.edge_mask]
        q_loss = float(sum(QUALITY_WEIGHT[int(k)] if b == ARABLE else 0.3 for k, b in zip(q, base_on_edge)))
        q_note = "Class 1 = 1.0, 2 = 0.7, 3 = 0.4"

    def k(key, title, v, lo, hi, unit, module, method, lower, dec=0, note=""):
        a, b = _band(v, lo, hi)
        return Kpi(key, title, v, a, b, unit, module, method, lower, dec, note)

    return [
        Kpi("flux", "Net carbon flux", flux, min(unc["flux"]), max(unc["flux"]), "tCO₂e per year", "Carbon",
            "Exact", True, 0, flux_note),
        Kpi("stock", "Change in carbon stock", stock, min(unc["stock"]), max(unc["stock"]), "tCO₂, one-off",
            "Carbon", "Exact", False, 0, stock_note),
        Kpi("avoided", "Avoided transport emissions", avoided, min(tr_rng), max(tr_rng), "tCO₂e per year (proxy)",
            "Transport", "Exact", False, 0, tr_note),
        k("cool", "Hot-day air temperature", cool, 0.6, 1.3, "°C, study-area mean", "Urban Cooling", "Emulated", True, 2),
        k("hot", "Residents in hottest 10% of cells", hot, 0.7, 1.2, "persons", "Urban Cooling", "Emulated", True,
          note=hot_note),
        k("nexp", "N export to receiving waters", n_exp, 0.5, 1.5, "kg N per year", "NDR", "Emulated", True,
          note=f"P: {fmt(p_exp)} kg per year"),
        k("qloss", "Arable land lost, quality-weighted", q_loss, 1.0, 1.0, f"weighted ha ({n_edge} ha actual)",
          "Farmland", "Exact", True, 1, note=q_note),
        k("take", "Greenfield land take", float(n_edge), 1.0, 1.0, "ha built on non-built land", "Farmland", "Exact", True),
    ]


def phosphorus_export(sc: Scenario) -> float:
    """kg P per year change (emulated by the NDR surrogate in the real tool)."""
    return -sc.n_wetland * 1.2


def out_of_range(lv: Levers) -> list[str]:
    msgs = []
    if lv.canopy > TRAINING_RANGE["canopy"]:
        msgs.append(f"canopy above +{TRAINING_RANGE['canopy']}%")
    if lv.wetland_ha > TRAINING_RANGE["wetland_ha"]:
        msgs.append(f"wetlands above {TRAINING_RANGE['wetland_ha']} ha")
    if lv.roofs > TRAINING_RANGE["roofs"]:
        msgs.append(f"green roofs above {TRAINING_RANGE['roofs']}%")
    return msgs


def fmt(v: float, decimals: int = 0) -> str:
    if abs(v) < 10 ** -(decimals + 1):
        return "0"
    sign = "−" if v < 0 else "+"
    return f"{sign}{abs(v):,.{decimals}f}"


# ---------- heat exposure ----------

def _local_mean(v: np.ndarray, valid: np.ndarray, r: int = 2) -> np.ndarray:
    """Mean of valid cells within r cells (a (2r+1) x (2r+1) window), for neighbourhood cooling."""
    x = np.where(valid, v, 0.0)
    w = valid.astype(float)
    pad = lambda a: np.pad(a, r)
    cs = lambda a: pad(a).cumsum(0).cumsum(1)
    def box(a):
        c = np.pad(cs(a), ((1, 0), (1, 0)))
        n = 2 * r + 1
        return c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]
    return box(x) / np.maximum(box(w), 1e-9)


# Green roofs on dense and industrial cells: a vegetated roof can be 10-20 °C cooler than a dark roof at
# midday; with flat roofs about a third of the building area and buildings about 40% of a dense cell, a
# fully greened roof stock lowers the cell's surface temperature by roughly 1.5 °C, so 0.015 °C per %.
ROOF_LST_PER_PCT = 0.015


def class_lst(grid: Grid) -> dict:
    """Median summer surface temperature of each land-cover class in the study area (°C)."""
    out = {}
    for c in np.unique(grid.cls[grid.mask]):
        v = grid.lst[grid.mask & (grid.cls == c)]
        v = v[np.isfinite(v)]
        if v.size:
            out[int(c)] = float(np.median(v))
    return out


def scenario_lst(grid: Grid, cls: np.ndarray, roofs: int, cm: dict | None = None) -> np.ndarray:
    """Surface temperature after a scenario: each changed cell shifts by the difference between the
    study area's median for its new and old class; green roofs cool dense and industrial cells."""
    cm = cm if cm is not None else class_lst(grid)
    v = grid.lst.copy()
    changed = (cls != grid.cls) & grid.mask
    if changed.any():
        new = np.array([cm.get(int(c), np.nan) for c in cls[changed]])
        old = np.array([cm.get(int(c), np.nan) for c in grid.cls[changed]])
        v[changed] = v[changed] + np.nan_to_num(new - old)
    return v - np.where(np.isin(cls, (DENSE, IND)), roofs * ROOF_LST_PER_PCT, 0)


def heat_index(grid: Grid, cls: np.ndarray, roofs: int) -> np.ndarray:
    """Cell heat index used for exposure: half the cell itself, half its surroundings within about 200 m,
    so trees and wetlands also cool neighbouring homes. With Landsat loaded it is surface temperature (°C);
    otherwise a land-cover placeholder."""
    if grid.lst is not None:
        v = scenario_lst(grid, cls, roofs)
        valid = grid.mask & np.isfinite(v)
        return np.where(valid, 0.5 * np.nan_to_num(v) + 0.5 * _local_mean(np.nan_to_num(v), valid), np.nan)
    # Class value plus small cell-to-cell variation, without the 0-1 cap of the map layer (the cap creates
    # ties at the threshold). Green roofs cool the street below only slightly: about 0.3 °C at 100% of
    # roofs, against roughly 6 °C between dense blocks and forest, hence 0.0005 per % of roofs.
    v = np.array([HEAT.get(int(c), np.nan) for c in cls.ravel()], dtype=float).reshape(cls.shape)
    v = v + grid.noise * 0.08 - np.where(np.isin(cls, (DENSE, IND)), roofs * 0.0005, 0)
    valid = grid.mask & ~np.isnan(v)
    return np.where(valid, 0.5 * np.nan_to_num(v) + 0.5 * _local_mean(np.nan_to_num(v), valid), np.nan)


def heat_exposure(grid: Grid, sc: Scenario, lv: Levers) -> tuple[float, str]:
    """Change in residents living in the hottest 10% of populated cells (threshold fixed at baseline).

    New residents (infill and edge growth) are added to their cells and given the study area's mix of
    age and sex. Returns the change in all residents and a note with the vulnerable groups."""
    base = heat_index(grid, grid.cls, 0)
    scen = heat_index(grid, sc.cls, lv.roofs)
    total = grid.pop["pop_total"]
    populated = (total > 0) & ~np.isnan(base)
    if not populated.any():
        return 0.0, "No residents in the study area"
    thr = np.percentile(base[populated], 90)
    new = np.zeros_like(total)
    new[(sc.cls == DENSE) & (grid.cls == LOW)] = RESIDENTS_PER_CELL
    new[sc.edge_mask] = RESIDENTS_PER_CELL
    hot_b = np.nan_to_num(base) >= thr
    hot_s = np.nan_to_num(scen) >= thr
    out = {}
    all_res = total[grid.mask].sum()
    for key in ("pop_total", "pop_0_4", "pop_65plus", "pop_80plus", "pop_women"):
        p = grid.pop[key]
        share = p[grid.mask].sum() / all_res if all_res > 0 else 0
        out[key] = float(((p + new * share) * hot_s).sum() - (p * hot_b).sum())
    exposed = float((total * hot_b).sum())
    note = (f"Of the change: children 0–4 {fmt(out['pop_0_4'])}, aged 65+ {fmt(out['pop_65plus'])}, "
            f"aged 80+ {fmt(out['pop_80plus'])}, women {fmt(out['pop_women'])}. "
            f"Baseline: {exposed:,.0f} residents in these cells. "
            + ("Landsat summer surface temperature 2022–2026; scenario changes estimated from class averages"
               if grid.lst is not None else "Heat index is a placeholder until Landsat and InVEST"))
    return out["pop_total"], note


# ---------- map layers ----------

HEAT = {DENSE: 1.0, IND: 0.95, LOW: 0.72, ARABLE: 0.55, GRASS: 0.45, GREEN: 0.35,
        CANOPY: 0.2, FOREST: 0.15, WET: 0.15, WATER: 0.05}
RETENTION = {WET: 1.0, FOREST: 0.7, CANOPY: 0.6, GRASS: 0.5, GREEN: 0.4, ARABLE: 0.12,
             LOW: 0.08, DENSE: 0.04, IND: 0.04, WATER: np.nan}


def heat_layer(grid: Grid, cls: np.ndarray, roofs: int) -> np.ndarray:
    v = np.array([HEAT.get(int(c), np.nan) for c in cls.ravel()], dtype=float).reshape(cls.shape)
    v = v - np.where(np.isin(cls, (DENSE, IND)), roofs * 0.004, 0)
    return np.clip(v + grid.noise * 0.08, 0, 1)


def retention_layer(cls: np.ndarray) -> np.ndarray:
    return np.array([RETENTION.get(int(c), np.nan) for c in cls.ravel()], dtype=float).reshape(cls.shape)


def farmland_layer(grid: Grid, cls: np.ndarray) -> np.ndarray:
    """Quality class per cell (1-3; 0 = not farmland). Without quality data every farmland cell is class 2."""
    quality = grid.quality if grid.quality is not None else np.full(cls.shape, 2)
    if grid.real and grid.farm is not None:
        # Arable and pasture blocks still farmed in the scenario; blocks without soil data show as class 2.
        farmed = np.isin(farm_block_layer(grid, cls), (1, 2))
        return np.where(farmed, np.where(quality > 0, quality, 2), 0)
    return np.where(np.isin(cls, (ARABLE, GRASS)), quality, 0)


def farm_block_layer(grid: Grid, cls: np.ndarray) -> np.ndarray:
    """Field-block group per cell (FARM_BLOCKS); farmland built on or turned to wetland drops out."""
    lost = (cls != grid.cls) & np.isin(cls, (DENSE, LOW, WET))
    return np.where(lost, 0, grid.farm)
