"""Results (KPIs) and map layers.

IMPORTANT: every coefficient here is an ILLUSTRATIVE placeholder so the
interface can be built and tested. They are not model output. The real
values come from the carbon, transport and farmland modules and the
InVEST-trained surrogate (design document, Sections 6 to 9).
"""

from dataclasses import dataclass

import numpy as np

from grid import ARABLE, CANOPY, DENSE, FOREST, GRASS, GREEN, IND, LOW, WATER, WET, Grid
from scenarios import Levers, Scenario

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


def compute_kpis(grid: Grid, sc: Scenario, lv: Levers, acc: Accounting) -> list[Kpi]:
    n_can, n_wet, n_edge, n_inf = sc.n_canopy, sc.n_wetland, sc.n_edge, sc.n_infill

    # Carbon (Section 6): stock change, plus ongoing fluxes and stock change spread over T.
    stock = n_can * 55 + n_wet * 30 - n_edge * 90 - n_inf * 5
    ch4 = n_wet * 0.4 * (27 / 28 if acc.gwp == "AR6" else 1.0)
    flux = -(n_can * 1.2) - (n_wet * 1.1) + ch4 - stock / acc.period_years

    # Avoided transport (Section 8.1), scaled by electric-car share.
    avoided = n_inf * 8.5 * (1 - acc.ev_share * 0.008) / 0.52

    # Cooling and nutrients (Section 7), emulated in the real tool.
    urban_cells = max(int(np.isin(grid.cls, (DENSE, LOW, IND, GREEN, CANOPY)).sum()), 1)
    cool = -(n_can / urban_cells * 1.5 + lv.roofs * 0.004 + n_wet / max(int(grid.mask.sum()), 1) * 0.3)
    hot = -(n_can * 15 + lv.roofs * 12)
    n_exp = -n_wet * 35.0
    p_exp = phosphorus_export(sc)

    # Farmland (Section 8.2).
    base_on_edge = grid.cls[sc.edge_mask]
    wet_new = (sc.cls == WET) & (grid.cls != WET)
    if grid.farm is not None and grid.quality is None:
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
        k("flux", "Net carbon flux", flux, 0.7, 1.35, "tCO₂e per year", "Carbon", "Exact", True),
        k("stock", "Change in carbon stock", stock, 0.75, 1.3, "tCO₂e, total", "Carbon", "Exact", False),
        k("avoided", "Avoided transport emissions", avoided, 0.6, 1.4, "tCO₂e per year (proxy)", "Transport", "Exact", False),
        k("cool", "Hot-day air temperature", cool, 0.6, 1.3, "°C, study-area mean", "Urban Cooling", "Emulated", True, 2),
        k("hot", "Residents in hottest 10% of cells", hot, 0.7, 1.2, "persons", "Urban Cooling", "Emulated", True),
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
    return np.where(np.isin(cls, (ARABLE, GRASS)), quality, 0)


def farm_block_layer(grid: Grid, cls: np.ndarray) -> np.ndarray:
    """Field-block group per cell (FARM_BLOCKS); farmland built on or turned to wetland drops out."""
    lost = (cls != grid.cls) & np.isin(cls, (DENSE, LOW, WET))
    return np.where(lost, 0, grid.farm)
