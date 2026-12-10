"""Results (KPIs) and map layers.

Carbon results come from carbon.py (cited parameters in carbon_params.csv), avoided transport emissions
from transport.py (transport_params.csv, calibrated by fit_vkt.py) and farmland results from farmland.py
(field blocks, soil indicator, farmland_weights.csv). The cooling-air and nutrient coefficients here are still ILLUSTRATIVE
placeholders until InVEST and the trained surrogate replace them (design document, Sections 7 and 9).
"""

from dataclasses import dataclass

import numpy as np

import carbon
import surrogate
import farmland
import transport
from grid import ARABLE, CANOPY, DENSE, FOREST, GRASS, GREEN, IND, LOW, WATER, WET, Grid
from scenarios import DEMAND_MAX, RESIDENTS_PER_CELL, Levers, Scenario

# Training range of the surrogate (Section 9.2). Outside it, the app warns.
# Lever ranges sampled for the surrogates' training set (run_training_set.LEVER_RANGES).
TRAINING_RANGE = {"demand": (0, 12000), "infill": (0, 100), "restrict": (0, 100), "canopy": (0, 40),
                  "roofs": (0, 60), "wetland_ha": (0, 150)}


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
    error: str = ""          # test error of an emulated result, shown on its card
    extra: float | None = None  # a second value carried with the card (P export on the N card)
    today: str = ""             # the current level in words, shown in the baseline column of Compare
    today_extra: str = ""       # the same for the second value (P on the N card)


def _err_fmt(v: float) -> str:
    """Round a test error to one significant figure for display, e.g. 0.00083 -> 0.001, 15.2 -> 15."""
    if v >= 10:
        return f"{v:,.0f}"
    if v >= 1:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    return f"{float(f'{v:.0e}'):g}" if v >= 0.001 else "0.001"


def _band(v: float, lo: float, hi: float) -> tuple[float, float]:
    a, b = v * lo, v * hi
    return (min(a, b), max(a, b))


def compute_kpis(grid: Grid, sc: Scenario, lv: Levers, acc: Accounting, ranges: bool = True) -> list[Kpi]:
    """ranges=False skips the carbon Monte Carlo (used by the optimiser, which only needs central values)."""
    n_can, n_wet = sc.n_canopy, sc.n_wetland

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

    # Cooling and nutrients (Section 7): surrogates of InVEST Urban Cooling and NDR (surrogate.py),
    # trained on InVEST runs of this study area; ranges are twice the test error on held-out scenarios.
    sb = surrogate.bundle(grid)
    sm = surrogate.metrics(grid.place) if sb is not None else None
    if sb is not None and sm is not None:
        maps = surrogate.predict(grid, sc.cls, lv.roofs, sb)
        w_after = surrogate.residents_after(grid, sc.cls)
        d_t = maps["t_air"] - sb.static["t_air"]
        cool = surrogate.resident_mean(d_t, w_after, sb.covered)
        n_exp = float(np.nansum(np.where(sb.covered, maps["n_exp"] - sb.static["n_exp"], 0.0)))
        p_exp = float(np.nansum(np.where(sb.covered, maps["p_exp"] - sb.static["p_exp"], 0.0)))
        tm = sm["targets"]
        e_t, e_n, e_p = (2 * tm[t]["result_rmse"] for t in ("t_air", "n_exp", "p_exp"))
        cool_rng, n_rng = (cool - e_t, cool + e_t), (n_exp - e_n, n_exp + e_n)
        _unit = {"t_air": " °C", "n_exp": " kg", "p_exp": " kg"}
        err = {t: f"R² {tm[t]['result_r2']:.2f}, ±{_err_fmt(tm[t]['result_mae'])}{_unit.get(t, '')}" for t in tm}
        cool_note = ("Hot-day afternoon air temperature where people live (residents after the scenario), "
                     f"calibrated on Landsat surface temperature; baseline {surrogate.resident_mean(sb.static['t_air'], w_after, sb.covered):.2f} °C")
        hot, hot_note, hot_rng = 0.0, "", (0.0, 0.0)
        if grid.pop is not None:
            hot, hot_note = heat_exposure(grid, sc, lv, sb.static["t_air"], maps["t_air"],
                                          "Hot-day air temperature per cell")
            # Range: the count with every changed cell's temperature shifted by the surrogate's cell error,
            # since many homes sit close to the hottest-10% threshold.
            e_cell = tm["t_air"].get("cell_rmse", 0.0) if ranges else 0.0
            moved = maps["t_air"] != sb.static["t_air"]
            hot_rng = (hot, hot) if not ranges else tuple(heat_exposure(grid, sc, lv, sb.static["t_air"], np.where(moved, maps["t_air"] + s * e_cell,
                                                                                     maps["t_air"]))[0]
                            for s in (-1, 1))
        n_note = (f"P: {fmt(p_exp, 1)} kg per year (±{_err_fmt(e_p)}). Swedish leaching values; "
                  "not yet checked against measured loads")
        method = "Emulated"
    else:
        urban_cells = max(int(np.isin(grid.cls, (DENSE, LOW, IND, GREEN, CANOPY)).sum()), 1)
        cool = -(n_can / urban_cells * 1.5 + lv.roofs * 0.004 + n_wet / max(int(grid.mask.sum()), 1) * 0.3)
        hot = -(n_can * 15 + lv.roofs * 12)
        hot_note = ""
        if grid.pop is not None:
            hot, hot_note = heat_exposure(grid, sc, lv)
        hot_rng = _band(hot, 0.7, 1.2)
        n_exp = -n_wet * 35.0
        p_exp = phosphorus_export(sc)
        cool_rng, n_rng = _band(cool, 0.6, 1.3), _band(n_exp, 0.5, 1.5)
        err = {"t_air": "not trained for this area", "n_exp": "not trained for this area"}
        cool_note, n_note = "Illustrative: no surrogate for this study area", f"P: {fmt(p_exp)} kg per year (illustrative)"
        method = "Illustrative"

    # Today's levels, for the baseline column of the Compare tab.
    import json
    import re
    today = {"stock": f"{cr.stock_base_tc / 1e6:,.2f} Mt C stored",
             "avoided": f"{tr.vkt_area_mean:,.0f} km by car per resident a year",
             "qloss": "none", "take": "none", "flux": "reference (only changes are modelled)"}
    if method == "Emulated":
        today["cool"] = cool_note.rsplit("baseline ", 1)[-1] + " on a hot day"
    m_hot = re.search(r"Baseline: ([\d,]+) residents", hot_note or "")
    if m_hot:
        today["hot"] = f"{m_hot.group(1)} residents"
    try:
        ndr = json.loads((surrogate.HERE / "ndr_baseline.json").read_text()).get(grid.place, {}).get("study_area", {})
        sb_full = method == "Emulated" and surrogate.bundle(grid).covered.sum() >= 0.95 * grid.mask.sum()
        if ndr and sb_full:
            today["nexp"] = f"{ndr['n_total_export']['kg_per_year']:,.0f} kg N a year"
            today["p_today"] = f"{ndr['p_surface_export']['kg_per_year']:,.0f} kg P a year"
    except (OSError, KeyError, ValueError, AttributeError):
        pass

    # Farmland (Section 8.2): farmland.py, weights in farmland_weights.csv.
    fr = farmland.evaluate(grid, sc.cls, sc.edge_mask)
    q_loss = fr.weighted_ha
    q_note, take_note = farmland.notes(fr)

    def k(key, title, v, lo, hi, unit, module, method, lower, dec=0, note=""):
        a, b = _band(v, lo, hi)
        return Kpi(key, title, v, a, b, unit, module, method, lower, dec, note)

    out = [
        Kpi("flux", "Net carbon flux", flux, min(unc["flux"]), max(unc["flux"]), "tCO₂e per year", "Carbon",
            "Exact", True, 0, flux_note),
        Kpi("stock", "Change in carbon stock", stock, min(unc["stock"]), max(unc["stock"]), "tCO₂, one-off",
            "Carbon", "Exact", False, 0, stock_note),
        Kpi("avoided", "Avoided transport emissions", avoided, min(tr_rng), max(tr_rng), "tCO₂e per year (proxy)",
            "Transport", "Exact", False, 0, tr_note),
        Kpi("cool", "Hot-day air temperature", cool, min(cool_rng), max(cool_rng), "°C where residents live",
            "Heat", method, True, 3, cool_note, err.get("t_air", "")),
        Kpi("hot", "Residents in hottest 10% of cells", hot, min(hot_rng + (hot,)), max(hot_rng + (hot,)), "persons",
            "Heat", method, True, 0, hot_note, err.get("t_air", "")),
        Kpi("nexp", "N export to receiving waters", n_exp, min(n_rng), max(n_rng), "kg N per year", "Water", method,
            True, 0, n_note, err.get("n_exp", ""), extra=p_exp),
        Kpi("qloss", "Arable land lost, quality-weighted", q_loss, fr.weighted_low, fr.weighted_high,
            f"weighted ha ({fr.arable_ha + fr.pasture_ha:.0f} ha farmland built on)", "Farmland", "Exact", True, 1,
            q_note),
        Kpi("take", "Greenfield land take", fr.take_ha, fr.take_ha, fr.take_ha, "ha built on non-built land",
            "Farmland", "Exact", True, 0, take_note),
    ]
    for kp in out:
        kp.today = today.get(kp.key, "")
        if kp.key == "nexp":
            kp.today_extra = today.get("p_today", "")
    return out


def phosphorus_export(sc: Scenario) -> float:
    """kg P per year change (emulated by the NDR surrogate in the real tool)."""
    return -sc.n_wetland * 1.2


def out_of_range(lv: Levers, grid: Grid | None = None) -> list[str]:
    """Reasons the emulated results may be unreliable: levers outside the sampled ranges, or a study area
    the surrogates were not trained on."""
    msgs = []
    for key, (lo, hi) in TRAINING_RANGE.items():
        if key == "demand" and grid is not None and getattr(grid, "place", None):
            hi = DEMAND_MAX.get(grid.place.capitalize(), hi)
        v = getattr(lv, key)
        if v < lo or v > hi:
            msgs.append(f"{key} = {v} (trained {lo}–{hi})")
    if grid is not None:
        sb = surrogate.bundle(grid)
        if sb is None:
            msgs.append("no surrogate trained for this study area")
        elif sb.covered.sum() < 0.95 * grid.mask.sum():
            msgs.append(f"{100 * (1 - sb.covered.sum() / grid.mask.sum()):.0f}% of the area lies outside the trained area")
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


def heat_exposure(grid: Grid, sc: Scenario, lv: Levers, base: np.ndarray | None = None,
                  scen: np.ndarray | None = None, source: str | None = None) -> tuple[float, str]:
    """Change in residents living in the hottest 10% of populated cells (threshold fixed at baseline).

    New residents (infill and edge growth) are added to their cells and given the study area's mix of
    age and sex. Returns the change in all residents and a note with the vulnerable groups."""
    if base is None or scen is None:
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
            + (source if source else
               "Landsat summer surface temperature 2022–2026; scenario changes estimated from class averages"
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
