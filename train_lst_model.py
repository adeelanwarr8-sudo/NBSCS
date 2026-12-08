"""Land surface temperature model (pipeline step; plan step 7).

Learns Landsat summer land surface temperature (grid column lst_c, median of clear June-August scenes
2022-2026) from 100 m land-cover features: the cell's own shares (buildings, paved, forest, arable, open
vegetation, wetland, water, bare), tree canopy, tree height and shrub cover, the same shares averaged over
the 300 m and 700 m neighbourhood, and distance to water and to built-up land. Gradient boosting
(scikit-learn HistGradientBoostingRegressor), scored by spatially blocked cross-validation: the grid is cut
into 2 km blocks and whole blocks are held out, so nearby cells never sit on both sides of a split.

Writes lst_model_<place>.joblib and lst_model_metrics.json. The model gives the surface-temperature
response to land-cover change, used to check and later replace the class averages in kpis.py.

    python train_lst_model.py grid_kristianstad.parquet grid_stockholm.parquet
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

OWN = ["frac_building", "frac_paved", "frac_forest", "frac_arable", "frac_open_veg", "frac_wetland",
       "frac_water", "frac_bare", "canopy_pct", "tree_h_m", "shrub_pct"]
NEIGH = ["frac_building", "frac_paved", "frac_forest", "frac_arable", "frac_open_veg", "frac_water", "canopy_pct"]
BLOCK_M = 2000


def features(df: pd.DataFrame) -> pd.DataFrame:
    r, c = df["row"].to_numpy(), df["col"].to_numpy()
    r0, c0 = r.min(), c.min()
    shape = (r.max() - r0 + 1, c.max() - c0 + 1)
    X = df[OWN].fillna(0.0).copy()
    for col in NEIGH:
        a = np.zeros(shape)
        a[r - r0, c - c0] = df[col].fillna(0.0).to_numpy()
        for size in (3, 7):
            X[f"{col}_n{size * 100}"] = uniform_filter(a, size=size, mode="nearest")[r - r0, c - c0]
    X["d_water_km"] = np.minimum(df["d_water_m"], 5e3) / 1e3
    X["d_built_km"] = np.minimum(df["d_built_m"], 5e3) / 1e3
    return X


def fit_place(path: Path) -> dict:
    df = pd.read_parquet(path)
    df = df[df["cls"] > 0].reset_index(drop=True)
    X_all = features(df)
    ok = df["lst_c"].notna().to_numpy()
    X, y = X_all[ok], df.loc[ok, "lst_c"].to_numpy()
    groups = (df.loc[ok, "x"] // BLOCK_M).astype(int).astype(str) + "_" + (df.loc[ok, "y"] // BLOCK_M).astype(int).astype(str)
    pred = np.full(len(y), np.nan)
    params = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = HistGradientBoostingRegressor(**params, random_state=0).fit(X.iloc[tr], y[tr])
        pred[te] = m.predict(X.iloc[te])
    model = HistGradientBoostingRegressor(**params, random_state=0).fit(X, y)
    place = path.stem.replace("grid_", "")
    joblib.dump({"model": model, "features": list(X.columns)}, path.with_name(f"lst_model_{place}.joblib"))
    # Class-average baseline (what kpis.py does now) for comparison, scored the same way.
    base = np.full(len(y), np.nan)
    cls = df.loc[ok, "cls"].to_numpy()
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        means = pd.Series(y[tr]).groupby(cls[tr]).mean()
        base[te] = pd.Series(cls[te]).map(means).fillna(y[tr].mean()).to_numpy()
    return {"place": place, "cells": int(ok.sum()), "cv": "GroupKFold, 5 folds, 2 km spatial blocks",
            "r2": round(float(r2_score(y, pred)), 3), "mae_c": round(float(mean_absolute_error(y, pred)), 2),
            "class_average_r2": round(float(r2_score(y, base)), 3),
            "class_average_mae_c": round(float(mean_absolute_error(y, base)), 2)}


def main() -> None:
    out = [fit_place(Path(p)) for p in sys.argv[1:]]
    for m in out:
        print(m)
    Path(Path(sys.argv[1]).with_name("lst_model_metrics.json")).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
