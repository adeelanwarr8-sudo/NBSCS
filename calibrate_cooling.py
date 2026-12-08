"""Calibrate InVEST Urban Cooling against the Landsat surface-temperature pattern (plan step 7).

Runs Urban Cooling (invest_runs.py) for a set of cooling-capacity weights and green-area cooling
distances, averages each run's air temperature and heat-mitigation index to the app's 100 m grid,
and scores it by the Spearman rank correlation with the Landsat summer land surface temperature
(grid column lst_c) over the study area. Records every run and the best one in cooling_calibration.json.

Rank correlation is used because Urban Cooling gives air temperature on a hot afternoon and Landsat
gives surface temperature near 10:00: their levels differ, but hotter places should rank hotter in both.

    python calibrate_cooling.py --nmd K_NMD2023bas_v2_1.tif --canopy K_NMD2023_Objekt_tackning_hojdintervall_5_till_45_v1_0.tif \
        --grid grid_kristianstad.parquet --aoi aoi_kristianstad_core.geojson --work runs/calib
"""

import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import invest_runs

WEIGHTS = [(0.6, 0.2, 0.2), (0.4, 0.2, 0.4), (0.33, 0.33, 0.34), (0.2, 0.2, 0.6), (0.5, 0.0, 0.5), (0.8, 0.1, 0.1),
           (0.1, 0.1, 0.8), (0.2, 0.0, 0.8), (0.0, 0.2, 0.8), (0.3, 0.1, 0.6)]
DISTANCES = [100, 450]


def to_grid(raster, grid: pd.DataFrame) -> np.ndarray:
    """Mean of a 10 m raster over each 100 m grid cell (NaN where the raster has no data)."""
    from osgeo import gdal
    ds = gdal.Open(str(raster))
    a = ds.GetRasterBand(1).ReadAsArray().astype(float)
    nd = ds.GetRasterBand(1).GetNoDataValue()
    if nd is not None:
        a[a == nd] = np.nan
    x0, px, _, y0, _, py = ds.GetGeoTransform()
    k = int(round(100 / px))
    out = np.full(len(grid), np.nan)
    cx = ((grid["x"].to_numpy() - 50 - x0) / px).round().astype(int)
    cy = ((y0 - (grid["y"].to_numpy() + 50)) / -py).round().astype(int)
    ok = (cx >= 0) & (cy >= 0) & (cx + k <= a.shape[1]) & (cy + k <= a.shape[0])
    for i in np.flatnonzero(ok):
        blk = a[cy[i]:cy[i] + k, cx[i]:cx[i] + k]
        if np.isfinite(blk).any():
            out[i] = np.nanmean(blk)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nmd", required=True)
    ap.add_argument("--canopy", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--aoi", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()

    import geopandas as gpd
    import shapely
    area = shapely.union_all(gpd.read_file(a.aoi).to_crs(3006).geometry.values)
    g = pd.read_parquet(a.grid)
    g = g[shapely.contains_xy(area, g["x"].to_numpy(), g["y"].to_numpy()) & g["lst_c"].notna()].reset_index(drop=True)
    built = (g["frac_building"] + g["frac_paved"]) >= 0.2
    results = []
    for (ws, wa, we), dist in itertools.product(WEIGHTS, DISTANCES):
        tag = f"s{ws}_a{wa}_e{we}_d{dist}".replace(".", "")
        run = SimpleNamespace(nmd=a.nmd, canopy=a.canopy, aoi=a.aoi, out=str(Path(a.work) / tag), suffix="",
                              override={"cc_weight_shade": ws, "cc_weight_albedo": wa, "cc_weight_eti": we,
                                        "green_area_cooling_distance": dist})
        out = invest_runs.run_cooling(run)
        t = to_grid(out / "T_air.tif", g)
        hm = to_grid(out / "hm.tif", g)
        ok = np.isfinite(t)
        r_all = spearmanr(t[ok], g["lst_c"][ok]).statistic
        r_built = spearmanr(t[ok & built], g["lst_c"][ok & built]).statistic
        r_hm = spearmanr(hm[ok], g["lst_c"][ok]).statistic
        results.append({"weights": {"shade": ws, "albedo": wa, "eti": we}, "green_area_cooling_distance_m": dist,
                        "spearman_t_air_vs_lst": round(float(r_all), 3),
                        "spearman_t_air_vs_lst_built_cells": round(float(r_built), 3),
                        "spearman_hm_vs_lst": round(float(r_hm), 3), "cells": int(ok.sum())})
        print(results[-1])
    best = max(results, key=lambda r: r["spearman_t_air_vs_lst"])
    Path(invest_runs.HERE / "cooling_calibration.json").write_text(json.dumps(
        {"target": "Spearman rank correlation of InVEST air temperature with Landsat summer LST, 100 m cells",
         "study_area": Path(a.aoi).name, "runs": results, "best": best}, indent=2))
    print("Best:", best)


if __name__ == "__main__":
    main()
