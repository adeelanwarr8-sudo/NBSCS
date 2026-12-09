"""NBS placement search (design document, Section 9.5; plan step 11).

NSGA-II (pymoo) over the levers that place nature-based solutions and housing: infill share, tree canopy,
green roofs and wetland area. Each candidate is placed on the grid with the same scenario generator as
the map and scored with the same engine (carbon, transport, farmland exact; cooling and nutrients from the
InVEST surrogates). Objectives: lower net carbon flux and fewer residents in the hottest cells.
Constraints: all new residents housed, the land budget for NBS, and an optional cost ceiling
(nbs_costs.csv). Every evaluated candidate is returned, with the non-dominated ones flagged.
"""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from grid import DENSE, IND, Grid
from kpis import Accounting, compute_kpis
from scenarios import Levers, apply_levers

COSTS_CSV = Path(__file__).with_name("nbs_costs.csv")
STEPS = {"infill": (5, 0, 20), "canopy": (5, 0, 8), "roofs": (5, 0, 12), "wetland_ha": (10, 0, 15)}  # step, lo, hi
COLS = ["infill", "canopy", "roofs", "wetland_ha", "canopy_ha", "roof_ha", "land_ha", "cost_msek",
        "carbon", "heat", "nutrient", "farmland", "unmet", "pareto", "score"]


def load_costs() -> dict:
    with open(COSTS_CSV, newline="", encoding="utf-8") as f:
        return {r["key"]: {k: (float(r[k]) if k in ("low", "central", "high") else r[k]) for k in r}
                for r in csv.DictReader(f)}


def roof_ha_per_pct(grid: Grid) -> float:
    """Roof area (ha) greened per 1% of eligible roofs: building share of dense and industrial cells."""
    if grid.frac is not None and "building" in grid.frac:
        roofs = grid.frac["building"][np.isin(grid.cls, (DENSE, IND)) & grid.mask].sum()
    else:
        roofs = 0.4 * np.isin(grid.cls, (DENSE, IND)).sum()  # synthetic grid: buildings about 40% of a cell
    return float(roofs) / 100.0


def cost_msek(n_canopy: int, n_wetland: int, roof_ha: float, costs: dict, which: str = "central") -> float:
    return (n_canopy * costs["canopy"][which] + n_wetland * costs["wetland"][which]
            + roof_ha * 1e4 * costs["green_roof"][which]) / 1e6


def evaluate(grid: Grid, lv: Levers, acc: Accounting, costs: dict, rha: float) -> dict:
    sc = apply_levers(grid, lv)
    k = {x.key: x.central for x in compute_kpis(grid, sc, lv, acc, ranges=False)}
    roof_ha = lv.roofs * rha
    return {"infill": lv.infill, "canopy": lv.canopy, "roofs": lv.roofs, "wetland_ha": lv.wetland_ha,
            "canopy_ha": sc.n_canopy, "roof_ha": round(roof_ha, 1),
            "land_ha": round(sc.n_canopy + sc.n_wetland + roof_ha, 1),
            "cost_msek": round(cost_msek(sc.n_canopy, sc.n_wetland, roof_ha, costs), 1),
            "carbon": -k["flux"], "heat": -k["hot"], "nutrient": -k["nexp"], "farmland": -k["qloss"],
            "unmet": sc.unmet_residents}


def _finish(rows: list, weights: dict) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(rows).drop_duplicates(subset=["infill", "canopy", "roofs", "wetland_ha"]).reset_index(drop=True)
    c, h = df["carbon"].to_numpy(), df["heat"].to_numpy()
    dominated = np.array([((c >= c[i]) & (h >= h[i]) & ((c > c[i]) | (h > h[i]))).any() for i in range(len(df))])
    df["pareto"] = ~dominated
    score = np.zeros(len(df))
    for col, w in weights.items():
        v = df[col].to_numpy(dtype=float)
        rngv = v.max() - v.min()
        score += w * ((v - v.min()) / rngv if rngv else 0)
    df["score"] = score
    return df.sort_values("carbon").reset_index(drop=True)[COLS]


def search(grid: Grid, base: Levers, acc: Accounting, budget_ha: int, weights: dict,
           cost_ceiling_msek: float | None = None, pop_size: int = 40, generations: int = 6,
           seed: int = 7) -> pd.DataFrame:
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.repair.rounding import RoundingRepair
    from pymoo.optimize import minimize

    costs = load_costs()
    rha = roof_ha_per_pct(grid)
    cache: dict = {}
    keys = list(STEPS)

    def levers(x) -> Levers:
        return replace(base, **{k: int(round(x[i])) * STEPS[k][0] for i, k in enumerate(keys)})

    def run(lv: Levers) -> dict:
        key = (lv.infill, lv.canopy, lv.roofs, lv.wetland_ha)
        if key not in cache:
            cache[key] = evaluate(grid, lv, acc, costs, rha)
        return cache[key]

    class Problem(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=len(keys), n_obj=2, n_ieq_constr=3,
                             xl=np.array([STEPS[k][1] for k in keys]), xu=np.array([STEPS[k][2] for k in keys]),
                             vtype=int)

        def _evaluate(self, x, out, *args, **kwargs):
            r = run(levers(x))
            out["F"] = [-r["carbon"], -r["heat"]]
            out["G"] = [r["land_ha"] - budget_ha, float(r["unmet"]),
                        (r["cost_msek"] - cost_ceiling_msek) if cost_ceiling_msek else -1.0]

    # Start from a Latin hypercube over the lever grid, so the first generation already spreads over the
    # whole range; NSGA-II then improves the front (the heat objective is a count, so the landscape is rough).
    from scipy.stats import qmc
    lo = np.array([STEPS[k][1] for k in keys])
    hi = np.array([STEPS[k][2] for k in keys])
    x0 = np.floor(lo + qmc.LatinHypercube(d=len(keys), seed=seed).random(pop_size) * (hi - lo + 1)).clip(lo, hi)
    algo = NSGA2(pop_size=pop_size, sampling=x0.astype(int),
                 crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
                 mutation=PM(eta=20, vtype=float, repair=RoundingRepair()), eliminate_duplicates=True)
    minimize(Problem(), algo, ("n_gen", generations), seed=seed, verbose=False)
    feasible = [r for r in cache.values() if r["unmet"] == 0 and r["land_ha"] <= budget_ha
                and (not cost_ceiling_msek or r["cost_msek"] <= cost_ceiling_msek)]
    return _finish(feasible, weights)


def random_search(grid: Grid, base: Levers, acc: Accounting, budget_ha: int, weights: dict,
                  n_samples: int = 240, seed: int = 7) -> pd.DataFrame:
    """The earlier placeholder search, kept as a benchmark for NSGA-II."""
    rng = np.random.default_rng(seed)
    costs, rha, rows = load_costs(), roof_ha_per_pct(grid), []
    for _ in range(n_samples):
        lv = replace(base, **{k: int(rng.integers(STEPS[k][1], STEPS[k][2] + 1)) * STEPS[k][0] for k in STEPS})
        r = evaluate(grid, lv, acc, costs, rha)
        if r["unmet"] == 0 and r["land_ha"] <= budget_ha:
            rows.append(r)
    return _finish(rows, weights)
