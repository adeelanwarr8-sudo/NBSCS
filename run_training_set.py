"""Training set for the surrogates (pipeline step; plan step 8). Runs in the InVEST environment.

1. Baseline: runs Urban Cooling and NDR once (invest_runs.py) to prepare the clipped inputs.
2. Templates: the typical land-cover make-up of each class a scenario can create, measured on the
   baseline 10 m raster (scenario_lulc.make_templates), saved as surrogate_templates_<place>.json.
3. Scenarios: Latin hypercube sample over the app's lever ranges (LEVER_RANGES), plus the baseline.
   Each scenario is placed on the grid with the app's own scenario generator (scenarios.apply_levers),
   written into the 10 m land cover (scenario_lulc.burn) and run through Urban Cooling and NDR.
4. Each run is averaged to the app's 100 m cells and saved as <work>/<place>/scen_<i>.npz:
   air temperature, heat-mitigation index, N and P export (kg/ha/yr), the scenario's class map and levers.
Runs already saved are skipped, so the script can be stopped and restarted.

    python run_training_set.py --place kristianstad --nmd K_NMD2023bas_v2_1.tif \
        --canopy K_NMD2023_Objekt_tackning_hojdintervall_5_till_45_v1_0.tif --aoi aoi_kristianstad_core.geojson \
        --dem K_DEM_GLO30.tif --runoff K_PRECIP_ERA5L_2015_2024.tif --watersheds K_SVAR.gpkg \
        --work runs/training --n 60 [--max-minutes 9]
"""

import argparse
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import invest_runs
import scenario_lulc
from grid import load_real_grid
from scenarios import Levers, apply_levers

DEMAND_RANGE = {"kristianstad": (0, 25000), "stockholm": (0, 150000)}  # as scenarios.DEMAND_MAX
LEVER_RANGES = {"demand": (0, 12000), "infill": (0, 100), "restrict": (0, 100), "canopy": (0, 40),
                "roofs": (0, 60), "wetland_ha": (0, 150)}
INFILL_RADIUS = {"kristianstad": 12, "stockholm": 60}  # as app.REAL_GRIDS
BASELINE = Levers(demand=0, infill=0, restrict=100, canopy=0, roofs=0, wetland_ha=0)


def sample(n: int, seed: int, place: str | None = None) -> list[Levers]:
    from scipy.stats import qmc
    ranges = dict(LEVER_RANGES, **({"demand": DEMAND_RANGE[place]} if place in DEMAND_RANGE else {}))
    u = qmc.LatinHypercube(d=len(ranges), seed=seed).random(n)
    out = [BASELINE]
    for row in u:
        kw = {k: int(round(lo + v * (hi - lo))) for (k, (lo, hi)), v in zip(ranges.items(), row)}
        out.append(Levers(**kw))
    return out


def read(path):
    from osgeo import gdal
    ds = gdal.Open(str(path))
    b = ds.GetRasterBand(1)
    return b.ReadAsArray(), ds.GetGeoTransform(), b.GetNoDataValue(), ds


def write_like(arr, ref_ds, path, nodata):
    from osgeo import gdal
    drv = gdal.GetDriverByName("GTiff")
    o = drv.Create(str(path), ref_ds.RasterXSize, ref_ds.RasterYSize, 1, gdal.GDT_UInt16, ["COMPRESS=DEFLATE", "TILED=YES"])
    o.SetGeoTransform(ref_ds.GetGeoTransform())
    o.SetProjection(ref_ds.GetProjection())
    o.GetRasterBand(1).WriteArray(arr)
    o.GetRasterBand(1).SetNoDataValue(nodata)
    o = None


def to_cells(path, grid) -> np.ndarray:
    """Mean of a raster's valid pixels whose centres fall in each 100 m grid cell (NaN if none)."""
    a, gt, nd, _ = read(path)
    a = a.astype(float)
    ok = np.isfinite(a) & ((a != nd) if nd is not None else True)
    h, w = a.shape
    xs = gt[0] + (np.arange(w) + 0.5) * gt[1]
    ys = gt[3] + (np.arange(h) + 0.5) * gt[5]
    cc = np.floor((xs - grid.x0) / grid.cell).astype(int)
    rr = np.floor((grid.y0 - ys) / grid.cell).astype(int)
    R, C = np.meshgrid(rr, cc, indexing="ij")
    nr, nc = grid.cls.shape
    inside = ok & (R >= 0) & (R < nr) & (C >= 0) & (C < nc)
    idx = R[inside] * nc + C[inside]
    s = np.bincount(idx, weights=a[inside], minlength=nr * nc)
    n = np.bincount(idx, minlength=nr * nc)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan).reshape(nr, nc).astype(np.float32)


def run_engine(grid, scen_cls, roofs, cin: Path, nin: Path, templates: dict, settings: dict, run: Path,
               seed: int = 0) -> dict:
    """Write a scenario into the baseline land cover and run InVEST Urban Cooling and NDR on it.
    cin and nin are the inputs folders of a baseline cooling and NDR run (invest_runs.py). Returns the
    results averaged to the grid's 100 m cells: t_air, hm, n_exp, p_exp."""
    from natcap.invest import ndr, urban_cooling_model
    run.mkdir(parents=True, exist_ok=True)
    lulc_c, gt_c, nd_c, ds_c = read(cin / "lulc.tif")
    lulc_n, gt_n, nd_n, ds_n = read(nin / "lulc.tif")
    lc = scenario_lulc.burn(lulc_c, gt_c[0], gt_c[3], gt_c[1], grid, scen_cls, roofs, templates, int(nd_c), seed=seed)
    ln = scenario_lulc.burn(lulc_n, gt_n[0], gt_n[3], gt_n[1], grid, scen_cls, roofs, templates, int(nd_n), seed=seed)
    write_like(lc, ds_c, run / "lulc_cool.tif", nd_c)
    write_like(ln, ds_n, run / "lulc_ndr.tif", nd_n)
    urban_cooling_model.execute({
        "workspace_dir": str(run / "cool"), "results_suffix": "", "n_workers": -1,
        "lulc_raster_path": str(run / "lulc_cool.tif"), "ref_eto_raster_path": str(cin / "eto_constant.tif"),
        "aoi_vector_path": str(cin / "aoi.gpkg"), "biophysical_table_path": str(cin / "biophysical_cooling_run.csv"),
        "green_area_cooling_distance": settings["green_area_cooling_distance_m"],
        "t_air_average_radius": settings["t_air_average_radius_m"], "t_ref": settings["t_ref_c"],
        "uhi_max": settings["uhi_max_c"], "do_energy_valuation": False, "do_productivity_valuation": False,
        "cc_method": "factors", "cc_weight_shade": settings["cc_weight_shade"],
        "cc_weight_albedo": settings["cc_weight_albedo"], "cc_weight_eti": settings["cc_weight_eti"]})
    ndr.execute({
        "workspace_dir": str(run / "ndr"), "results_suffix": "", "n_workers": -1,
        "dem_path": str(nin / "dem.tif"), "lulc_path": str(run / "lulc_ndr.tif"),
        "runoff_proxy_path": str(nin / "runoff_proxy.tif"), "watersheds_path": str(nin / "watersheds.gpkg"),
        "biophysical_table_path": str(invest_runs.NDR_TABLE), "calc_p": True, "calc_n": True,
        "threshold_flow_accumulation": 1000, "k_param": 2.0, "subsurface_critical_length_n": 200.0,
        "subsurface_eff_n": 0.8, "flow_dir_algorithm": "MFD"})
    return {"t_air": to_cells(run / "cool" / "T_air.tif", grid), "hm": to_cells(run / "cool" / "hm.tif", grid),
            "n_exp": to_cells(run / "ndr" / "n_total_export.tif", grid),
            "p_exp": to_cells(run / "ndr" / "p_surface_export.tif", grid)}


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("place", "nmd", "canopy", "aoi", "dem", "runoff", "watersheds", "work"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-minutes", type=float, default=1e9)
    a = ap.parse_args()
    t_start = time.time()

    import geopandas as gpd
    import shapely

    work = Path(a.work) / a.place
    work.mkdir(parents=True, exist_ok=True)
    area = shapely.union_all(gpd.read_file(a.aoi).to_crs(3006).geometry.values)
    grid = load_real_grid(invest_runs.HERE / f"grid_{a.place}.parquet", area, INFILL_RADIUS[a.place])

    base_cool, base_ndr = work / "baseline_cooling", work / "baseline_ndr"
    if not (base_cool / "T_air.tif").exists():
        invest_runs.run_cooling(SimpleNamespace(nmd=a.nmd, canopy=a.canopy, aoi=a.aoi, out=str(base_cool),
                                                suffix="", override=None))
    if not (base_ndr / "n_total_export.tif").exists():
        invest_runs.run_ndr(SimpleNamespace(nmd=a.nmd, aoi=a.aoi, out=str(base_ndr), suffix="", dem=a.dem,
                                            runoff=a.runoff, watersheds=a.watersheds, tfa=1000))
    lulc_c, gt_c, nd_c, _ = read(base_cool / "inputs" / "lulc.tif")

    tpath = scenario_lulc.templates_path(a.place)
    templates = scenario_lulc.make_templates(grid, lulc_c, gt_c[0], gt_c[3], gt_c[1], int(nd_c))
    tpath.write_text(json.dumps({str(k): v for k, v in templates.items()}, indent=1))

    settings = json.loads(invest_runs.COOLING_SETTINGS.read_text())
    scenarios = sample(a.n, a.seed, a.place)
    (work / "scenarios.json").write_text(json.dumps([asdict(s) for s in scenarios], indent=1))
    for i, lv in enumerate(scenarios):
        dst = work / f"scen_{i:03d}.npz"
        if dst.exists():
            continue
        if (time.time() - t_start) / 60 > a.max_minutes:
            print("Time limit reached; rerun to continue.")
            break
        sc = apply_levers(grid, lv)
        run = work / f"run_{i:03d}"
        cells = run_engine(grid, sc.cls, lv.roofs, base_cool / "inputs", base_ndr / "inputs", templates, settings,
                           run, seed=i)
        np.savez_compressed(dst, **cells, cls=sc.cls.astype(np.int8), levers=json.dumps(asdict(lv)))
        shutil.rmtree(run, ignore_errors=True)
        print(f"{a.place} scenario {i}/{len(scenarios) - 1} done ({(time.time() - t_start) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
