"""Train the Urban Cooling and NDR surrogates (pipeline step; plan step 9).

Reads the training set from run_training_set.py (<work>/<place>/scen_*.npz). Scenario 0 is the
baseline. Every fifth scenario is held out for testing. For each target (air temperature, N export,
P export) a gradient-boosting model learns the change per 100 m cell from surrogate.features(). Scores:
  - cell level: R² of the predicted change on the held-out scenarios' affected cells;
  - result level: R² and errors of the study-area result the app shows (mean air-temperature change,
    total N and P export change), held-out scenarios only.
Writes surrogate_<place>.npz, surrogate_<place>_<target>.joblib and surrogate_metrics.json.

    python train_surrogates.py --work runs/training --places kristianstad stockholm
"""

import argparse
import datetime as dt
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

import scenario_lulc
import surrogate
from grid import load_real_grid
from run_training_set import INFILL_RADIUS, LEVER_RANGES
from scenarios import Levers

AOI = {"kristianstad": "aoi_kristianstad_core.geojson", "stockholm": "aoi_stockholm_municipality.geojson"}
MAX_ROWS = 500_000


def result(target, delta, covered, weights):
    """The result the app shows: resident-weighted mean change for air temperature, total change (kg/yr)
    for N and P export."""
    if target == "t_air":
        return surrogate.resident_mean(delta, weights, covered)
    return float(np.where(covered & np.isfinite(delta), delta, 0.0).sum())


def train_place(place: str, work: Path) -> dict:
    import geopandas as gpd
    import shapely
    area = shapely.union_all(gpd.read_file(surrogate.HERE / AOI[place]).to_crs(3006).geometry.values)
    grid = load_real_grid(surrogate.HERE / f"grid_{place}.parquet", area, INFILL_RADIUS[place])
    files = sorted((work / place).glob("scen_*.npz"))
    runs = [np.load(f) for f in files]
    base = runs[0]
    static = {k: base[k].astype(float) for k in ("t_air", "n_exp", "p_exp", "hm")}
    np.savez_compressed(surrogate.HERE / f"surrogate_{place}.npz", x0=grid.x0, y0=grid.y0,
                        **{k: v.astype(np.float32) for k, v in static.items()})
    templates = scenario_lulc.load_templates(place)
    covered = np.isfinite(static["t_air"]) & grid.mask
    base_ch = surrogate.channels(*scenario_lulc.scenario_shares(grid, grid.cls, 0, templates))

    data = {"train": [], "test": []}
    for i, z in enumerate(runs[1:], start=1):
        lv = Levers(**json.loads(str(z["levers"])))
        scen_ch = surrogate.channels(*scenario_lulc.scenario_shares(grid, z["cls"].astype(int), lv.roofs, templates))
        X, aff = surrogate.features(base_ch, scen_ch, static, covered)
        ys = {t: (z[t].astype(float) - static[t]) for t in surrogate.TARGETS}
        w = surrogate.residents_after(grid, z["cls"].astype(int))
        data["test" if i % 5 == 0 else "train"].append((i, X, aff, ys, w))

    out = {"trained": dt.date.today().isoformat(), "scenarios_train": len(data["train"]),
           "scenarios_test": len(data["test"]), "lever_ranges": LEVER_RANGES, "targets": {}}
    rng = np.random.default_rng(0)
    for t in surrogate.TARGETS:
        Xtr = np.vstack([X for _, X, _, _, _ in data["train"]])
        ytr = np.concatenate([ys[t][aff] for _, _, aff, ys, _ in data["train"]])
        ok = np.isfinite(ytr)
        Xtr, ytr = Xtr[ok], ytr[ok]
        if len(ytr) > MAX_ROWS:
            sel = rng.choice(len(ytr), MAX_ROWS, replace=False)
            Xtr, ytr = Xtr[sel], ytr[sel]
        model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.2, max_leaf_nodes=63,
                                              min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        model.fit(Xtr, ytr)
        joblib.dump({"model": model, "target": t}, surrogate.HERE / f"surrogate_{place}_{t}.joblib", compress=3)
        cell_true, cell_pred, res_true, res_pred = [], [], [], []
        for _, X, aff, ys, w in data["test"]:
            p = model.predict(X) if X.shape[0] else np.zeros(0)
            y = ys[t][aff]
            ok = np.isfinite(y)
            cell_true.append(y[ok])
            cell_pred.append(p[ok])
            full = np.zeros(grid.cls.shape)
            full[aff] = p
            res_true.append(result(t, ys[t], covered, w))
            res_pred.append(result(t, full, covered, w))
        ct, cp = np.concatenate(cell_true), np.concatenate(cell_pred)
        rt, rp = np.array(res_true), np.array(res_pred)
        out["targets"][t] = {
            "unit": "°C, resident-weighted mean change" if t == "t_air" else "kg per year, change",
            "cell_r2": round(float(r2_score(ct, cp)), 3),
            "cell_rmse": float(f"{np.sqrt(np.mean((ct - cp) ** 2)):.4g}"),
            "result_r2": round(float(r2_score(rt, rp)), 3),
            "result_mae": float(f"{mean_absolute_error(rt, rp):.4g}"),
            "result_rmse": float(f"{np.sqrt(np.mean((rt - rp) ** 2)):.4g}"),
            "result_range_invest": [float(f"{rt.min():.4g}"), float(f"{rt.max():.4g}")],
            "train_rows": int(len(ytr)),
        }
        print(place, t, out["targets"][t], flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--places", nargs="+", default=["kristianstad", "stockholm"])
    a = ap.parse_args()
    allm = json.loads(surrogate.METRICS.read_text()) if surrogate.METRICS.exists() else {}
    for p in a.places:
        allm[p] = train_place(p, Path(a.work))
    surrogate.METRICS.write_text(json.dumps(allm, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
