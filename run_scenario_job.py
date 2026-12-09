"""Full-engine run of one scenario (plan step 10): InVEST Urban Cooling and NDR on the scenario's own
land cover, instead of the surrogates. Called by the GitHub Actions workflow full_engine.yml when the app's
"Run full engine" button is pressed, or by hand on any machine with the InVEST environment.

    python run_scenario_job.py --settings settings.json --inputs engine_inputs --out result.json

settings.json: {"place": "kristianstad" | "stockholm", "levers": {...as scenarios.Levers...},
                "area": optional GeoJSON geometry in EPSG:3006 (a custom area; default the preset area)}
engine_inputs/<place>/cooling and /ndr hold the baseline InVEST inputs (make with --pack, below).
The result holds the same results the app shows from the surrogates, computed from the InVEST outputs.

    python run_scenario_job.py --pack runs/training --inputs engine_inputs   # build engine_inputs once
"""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

AOI = {"kristianstad": "aoi_kristianstad_core.geojson", "stockholm": "aoi_stockholm_municipality.geojson"}


def pack(training: Path, inputs: Path) -> None:
    """Copy the baseline InVEST inputs of each study area from the training work folder."""
    for place in AOI:
        for src, dst in (("baseline_cooling", "cooling"), ("baseline_ndr", "ndr")):
            s = training / place / src / "inputs"
            if not s.exists():
                continue
            d = inputs / place / dst
            d.mkdir(parents=True, exist_ok=True)
            for f in s.iterdir():
                if f.name.startswith("canopy"):
                    continue
                shutil.copy2(f, d / f.name)
    print("Packed", inputs)


def run(settings: dict, inputs: Path) -> dict:
    import geopandas as gpd
    import shapely

    import invest_runs
    import scenario_lulc
    import surrogate
    from grid import load_real_grid
    from kpis import heat_exposure
    from run_training_set import INFILL_RADIUS, run_engine
    from scenarios import Levers, apply_levers

    t0 = time.time()
    place = settings["place"]
    if settings.get("area"):
        area = shapely.geometry.shape(settings["area"])
    else:
        area = shapely.union_all(gpd.read_file(invest_runs.HERE / AOI[place]).to_crs(3006).geometry.values)
    grid = load_real_grid(invest_runs.HERE / f"grid_{place}.parquet", area, INFILL_RADIUS[place])
    lv = Levers(**settings["levers"])
    sc = apply_levers(grid, lv)
    templates = scenario_lulc.load_templates(place)
    cool = json.loads(invest_runs.COOLING_SETTINGS.read_text())
    with tempfile.TemporaryDirectory() as d:
        cells = run_engine(grid, sc.cls, lv.roofs, inputs / place / "cooling", inputs / place / "ndr", templates,
                           cool, Path(d))
    b = surrogate.bundle(grid)
    base = b.static
    covered = np.isfinite(base["t_air"]) & np.isfinite(cells["t_air"]) & grid.mask
    w = surrogate.residents_after(grid, sc.cls)
    out = {"place": place, "levers": settings["levers"], "cells_covered": int(covered.sum()),
           "cells_in_area": int(grid.mask.sum()),
           "cool_c": surrogate.resident_mean(cells["t_air"] - base["t_air"], w, covered),
           "n_exp_kg": float(np.nansum(np.where(covered, cells["n_exp"] - base["n_exp"], 0.0))),
           "p_exp_kg": float(np.nansum(np.where(covered, cells["p_exp"] - base["p_exp"], 0.0)))}
    if grid.pop is not None:
        out["hot_residents"], _ = heat_exposure(grid, sc, lv, base["t_air"], np.where(covered, cells["t_air"], base["t_air"]))
    pred = surrogate.predict(grid, sc.cls, lv.roofs, b)
    out["surrogate"] = {"cool_c": surrogate.resident_mean(pred["t_air"] - base["t_air"], w, covered),
                        "n_exp_kg": float(np.nansum(np.where(covered, pred["n_exp"] - base["n_exp"], 0.0))),
                        "p_exp_kg": float(np.nansum(np.where(covered, pred["p_exp"] - base["p_exp"], 0.0)))}
    out["minutes"] = round((time.time() - t0) / 60, 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings")
    ap.add_argument("--inputs", default="engine_inputs")
    ap.add_argument("--out", default="result.json")
    ap.add_argument("--pack")
    a = ap.parse_args()
    if a.pack:
        pack(Path(a.pack), Path(a.inputs))
        return
    raw = a.settings
    settings = json.loads(Path(raw).read_text() if Path(raw).exists() else raw)
    res = run(settings, Path(a.inputs))
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
