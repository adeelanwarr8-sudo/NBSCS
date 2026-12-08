"""InVEST runs for the baseline (pipeline step; plan step 7). Runs in an environment with natcap.invest
(conda-forge; see PIPELINE.md), not in the Streamlit app.

    python invest_runs.py cooling --nmd K_NMD2023bas_v2_1.tif --canopy K_NMD2023_Objekt_tackning_hojdintervall_5_till_45_v1_0.tif \
        --aoi aoi_kristianstad_core.geojson --out runs/kristianstad_cooling
    python invest_runs.py ndr --nmd ... --dem dem.tif --runoff precip.tif --watersheds basins.gpkg --aoi ... --out runs/kristianstad_ndr

Cooling (Urban Cooling, "factors" method for daytime):
  - land cover: NMD2023 base layer, 10 m, clipped to the study area plus a 1 km margin;
  - shade per class: mean share of each class covered by objects 5-45 m high (NMD additional layer),
    measured inside the clipped area, so it is the class's own tree cover in this town; buildings get 0;
  - Kc, albedo and green-area flags: biophysical_cooling.csv (sources in its columns);
  - reference evapotranspiration: one constant value. With a constant ET0 the model's evapotranspiration
    index equals Kc, so the value itself does not change the result;
  - T_ref, UHI_max, air-blending and cooling distances: cooling_settings.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
COOLING_TABLE = HERE / "biophysical_cooling.csv"
COOLING_SETTINGS = HERE / "cooling_settings.json"
NDR_TABLE = HERE / "biophysical_ndr.csv"
MARGIN_M = 1000
COVER_MID = {5: 2.5, 10: 7.5, 20: 15, 30: 25, 40: 35, 50: 45, 60: 55, 70: 65, 80: 75, 90: 85, 100: 95}


def _clip(src, bounds, dst, dtype=None, nodata=None):
    from osgeo import gdal
    gdal.UseExceptions()
    xmin, ymin, xmax, ymax = bounds
    opts = gdal.TranslateOptions(projWin=[xmin, ymax, xmax, ymin], outputType=dtype or gdal.GDT_Unknown,
                                 noData=nodata, creationOptions=["COMPRESS=DEFLATE", "TILED=YES"])
    gdal.Translate(str(dst), str(src), options=opts)
    return dst


def _read(path):
    from osgeo import gdal
    ds = gdal.Open(str(path))
    return ds.GetRasterBand(1).ReadAsArray(), ds


def _aoi(path, out_dir):
    import geopandas as gpd
    g = gpd.read_file(path).to_crs(3006)
    g = g.dissolve().reset_index(drop=True)[["geometry"]]
    dst = out_dir / "aoi.gpkg"
    g.to_file(dst)
    xmin, ymin, xmax, ymax = g.total_bounds
    b = [np.floor((xmin - MARGIN_M) / 100) * 100, np.floor((ymin - MARGIN_M) / 100) * 100,
         np.ceil((xmax + MARGIN_M) / 100) * 100, np.ceil((ymax + MARGIN_M) / 100) * 100]
    return dst, b


def class_shade(lulc, canopy, nodata=65535):
    """Mean share (0-1) of each class covered by objects 5-45 m. The NMD additional layer stores cover
    classes (5, 10, 20 ... 100); each is read as its midpoint (product description tables 4 and 5, as in
    build_grid.py), and 255 (no object) as 0."""
    ok = lulc != nodata
    lut = np.zeros(256, dtype=float)
    for code, mid in COVER_MID.items():
        lut[code] = mid
    cov = lut[canopy.astype(np.uint8)]
    out = {}
    for c in np.unique(lulc[ok]):
        m = ok & (lulc == c)
        out[int(c)] = float(cov[m].mean() / 100.0)
    out[51] = 0.0  # buildings: the object layer sees the building itself, not tree shade
    return out


def write_cooling_table(base_csv, shade, dst):
    import pandas as pd
    t = pd.read_csv(base_csv)
    t["shade"] = [round(shade.get(int(c), 0.0), 4) for c in t["lucode"]]
    t[["lucode", "description", "kc", "albedo", "shade", "green_area", "building_intensity"]].to_csv(dst, index=False)
    return dst


def run_cooling(a) -> Path:
    from osgeo import gdal
    from natcap.invest import urban_cooling_model
    out = Path(a.out)
    inp = out / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    aoi_path, bounds = _aoi(a.aoi, inp)
    lulc_p = _clip(a.nmd, bounds, inp / "lulc.tif", gdal.GDT_UInt16, 65535)
    can_p = _clip(a.canopy, bounds, inp / "canopy_5_45.tif", gdal.GDT_Byte, 255)
    lulc, ds = _read(lulc_p)
    canopy, _ = _read(can_p)
    shade = class_shade(lulc, canopy)
    table = write_cooling_table(COOLING_TABLE, shade, inp / "biophysical_cooling_run.csv")

    s = json.loads(COOLING_SETTINGS.read_text())
    eto = inp / "eto_constant.tif"
    drv = gdal.GetDriverByName("GTiff")
    e = drv.Create(str(eto), ds.RasterXSize, ds.RasterYSize, 1, gdal.GDT_Float32, ["COMPRESS=DEFLATE"])
    e.SetGeoTransform(ds.GetGeoTransform())
    e.SetProjection(ds.GetProjection())
    e.GetRasterBand(1).Fill(float(s["et0_mm_day"]))
    e.GetRasterBand(1).SetNoDataValue(-1)
    e = None

    args = {
        "workspace_dir": str(out), "results_suffix": a.suffix or "", "n_workers": -1,
        "lulc_raster_path": str(lulc_p), "ref_eto_raster_path": str(eto), "aoi_vector_path": str(aoi_path),
        "biophysical_table_path": str(table), "green_area_cooling_distance": s["green_area_cooling_distance_m"],
        "t_air_average_radius": s["t_air_average_radius_m"], "t_ref": s["t_ref_c"], "uhi_max": s["uhi_max_c"],
        "do_energy_valuation": False, "do_productivity_valuation": False, "cc_method": "factors",
        "cc_weight_shade": s["cc_weight_shade"], "cc_weight_albedo": s["cc_weight_albedo"],
        "cc_weight_eti": s["cc_weight_eti"],
    }
    for k, v in (a.override or {}).items():
        args[k] = v
    urban_cooling_model.execute(args)
    print("Urban Cooling finished:", out)
    return out


def run_ndr(a) -> Path:
    from osgeo import gdal
    from natcap.invest import ndr
    out = Path(a.out)
    inp = out / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    aoi_path, bounds = _aoi(a.aoi, inp)
    # NDR needs all rasters aligned; InVEST aligns them to the DEM. Land cover at 10 m is aggregated by
    # majority to the DEM grid inside InVEST.
    lulc_p = _clip(a.nmd, bounds, inp / "lulc.tif", gdal.GDT_UInt16, 65535)
    args = {
        "workspace_dir": str(out), "results_suffix": a.suffix or "", "n_workers": -1,
        "dem_path": a.dem, "lulc_path": str(lulc_p), "runoff_proxy_path": a.runoff,
        "watersheds_path": a.watersheds, "biophysical_table_path": str(NDR_TABLE),
        "calc_p": True, "calc_n": True, "threshold_flow_accumulation": a.tfa,
        "k_param": 2.0, "subsurface_critical_length_n": 200.0, "subsurface_eff_n": 0.8,
        "flow_dir_algorithm": "MFD",
    }
    ndr.execute(args)
    print("NDR finished:", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["cooling", "ndr"])
    ap.add_argument("--nmd", required=True)
    ap.add_argument("--canopy")
    ap.add_argument("--aoi", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--dem")
    ap.add_argument("--runoff")
    ap.add_argument("--watersheds")
    ap.add_argument("--tfa", type=int, default=1000)
    a = ap.parse_args()
    a.override = None
    run_cooling(a) if a.model == "cooling" else run_ndr(a)


if __name__ == "__main__":
    main()
