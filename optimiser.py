"""NBS placement search (design document, Section 9.5).

Placeholder for NSGA-II on the surrogate: samples lever combinations within
a land budget, evaluates each with the same engine as the map, and keeps the
options that no other option beats on both carbon and heat relief.
"""

from dataclasses import replace

import numpy as np
import pandas as pd

from grid import Grid
from kpis import Accounting, compute_kpis
from scenarios import Levers, apply_levers

ROOF_HA_PER_PCT = 0.3  # ha of roof area per % of eligible roofs (illustrative)


def search(grid: Grid, base: Levers, acc: Accounting, budget_ha: int, weights: dict,
           n_samples: int = 600, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_samples):
        lv = replace(
            base,
            infill=int(rng.integers(6, 21) * 5),
            canopy=int(rng.integers(0, 7) * 5),
            roofs=int(rng.integers(0, 11) * 5),
            wetland_ha=int(rng.integers(0, 13) * 10),
        )
        sc = apply_levers(grid, lv)
        land = sc.n_canopy + sc.n_wetland + lv.roofs * ROOF_HA_PER_PCT
        if land > budget_ha:
            continue
        k = {x.key: x.central for x in compute_kpis(grid, sc, lv, acc, ranges=False)}
        rows.append({
            "infill": lv.infill, "canopy": lv.canopy, "roofs": lv.roofs, "wetland_ha": lv.wetland_ha,
            "canopy_ha": sc.n_canopy, "roof_ha": round(lv.roofs * ROOF_HA_PER_PCT, 1), "land_ha": round(land, 1),
            "carbon": -k["flux"], "heat": -k["hot"], "nutrient": -k["nexp"], "farmland": -k["qloss"],
            "unmet": sc.unmet_residents,
        })
    cols = ["infill", "canopy", "roofs", "wetland_ha", "canopy_ha", "roof_ha", "land_ha",
            "carbon", "heat", "nutrient", "farmland", "unmet", "pareto", "score"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows).drop_duplicates(subset=["infill", "canopy", "roofs", "wetland_ha"]).reset_index(drop=True)
    df = df[df["unmet"] == 0].reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=cols)

    # Pareto front on carbon reduction vs heat relief (higher is better for both).
    c, h = df["carbon"].to_numpy(), df["heat"].to_numpy()
    dominated = np.array([((c >= c[i]) & (h >= h[i]) & ((c > c[i]) | (h > h[i]))).any() for i in range(len(df))])
    df["pareto"] = ~dominated

    # Weighted score across all four objectives, each scaled 0-1.
    score = np.zeros(len(df))
    for col, w in weights.items():
        v = df[col].to_numpy(dtype=float)
        rngv = v.max() - v.min()
        score += w * ((v - v.min()) / rngv if rngv else 0)
    df["score"] = score
    return df.sort_values("carbon").reset_index(drop=True)
