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


def _with_nodata(src, dst, nodata=-9999.0):
    """Copy a float raster with NaN replaced by an explicit nodata value. Earth Engine exports leave
    pixels outside the data as NaN without declaring nodata, and InVEST's pit filling then fails."""
    from osgeo import gdal
    gdal.UseExceptions()
    ds = gdal.Open(str(src))
    a = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
    old = ds.GetRasterBand(1).GetNoDataValue()
    bad = ~np.isfinite(a) | ((a == old) if old is not None else False)
    a[bad] = nodata
    out = gdal.GetDriverByName("GTiff").Create(str(dst), ds.RasterXSize, ds.RasterYSize, 1, gdal.GDT_Float32,
                                               ["COMPRESS=DEFLATE", "TILED=YES"])
    out.SetGeoTransform(ds.GetGeoTransform())
    out.SetProjection(ds.GetProjection())
    out.GetRasterBand(1).WriteArray(a)
    out.GetRasterBand(1).SetNoDataValue(nodata)
    out = None
    return dst


def prepare_watersheds(src, bounds, dst):
    """Watersheds (SMHI SVAR sub-catchments or HydroBASINS) in SWEREF 99 TM, cut to the DEM extent and
    kept as MultiPolygons (InVEST refuses other geometry types), with an integer ws_id and a name."""
    import geopandas as gpd
    import shapely
    g = gpd.read_file(src).to_crs(3006)
    g["geometry"] = g.intersection(shapely.box(*bounds))

    def poly(geom):
        parts = [q for p in shapely.get_parts(geom) if p.geom_type in ("Polygon", "MultiPolygon")
                 for q in shapely.get_parts(p)]
        return shapely.MultiPolygon(parts) if parts else None
    g["geometry"] = g.geometry.apply(poly)
    g = g[g.geometry.notna() & (g.area > 1e4)].reset_index(drop=True)
    g["ws_id"] = np.arange(1, len(g) + 1)
    name = next((c for c in ("NAME", "HYBAS_ID") if c in g.columns), None)
    g["ws_name"] = g[name].astype(str) if name else g["ws_id"].astype(str)
    g[["ws_id", "ws_name", "geometry"]].to_file(dst)
    return dst


def run_ndr(a) -> Path:
    from osgeo import gdal
    from natcap.invest import ndr
    out = Path(a.out)
    inp = out / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    # Land cover is clipped to the DEM's extent (the study area plus the margin of the DEM export), so
    # whole watersheds around the study area are modelled. InVEST aligns all rasters to the DEM grid.
    d = gdal.Open(a.dem)
    gt = d.GetGeoTransform()
    bounds = [gt[0], gt[3] + gt[5] * d.RasterYSize, gt[0] + gt[1] * d.RasterXSize, gt[3]]
    lulc_p = _clip(a.nmd, bounds, inp / "lulc.tif", gdal.GDT_UInt16, 65535)
    dem_p = _with_nodata(a.dem, inp / "dem.tif")
    ws_p = prepare_watersheds(a.watersheds, bounds, inp / "watersheds.gpkg")
    runoff_p = _with_nodata(a.runoff, inp / "runoff_proxy.tif")
    args = {
        "workspace_dir": str(out), "results_suffix": a.suffix or "", "n_workers": -1,
        "dem_path": str(dem_p), "lulc_path": str(lulc_p), "runoff_proxy_path": str(runoff_p),
        "watersheds_path": str(ws_p), "biophysical_table_path": str(NDR_TABLE),
        "calc_p": True, "calc_n": True, "threshold_flow_accumulation": a.tfa,
        "k_param": 2.0, "subsurface_critical_length_n": 200.0, "subsurface_eff_n": 0.8,
        "flow_dir_algorithm": "MFD",
    }
    ndr.execute(args)
    print("NDR finished:", out)
    summary = summarise_ndr(out, a.aoi)
    # One file for all study areas, keyed by the AOI file name (aoi_<place>_....geojson -> <place>).
    place = Path(a.aoi).stem.split("_")[1] if Path(a.aoi).stem.startswith("aoi_") else Path(a.aoi).stem
    path = HERE / "ndr_baseline.json"
    allres = json.loads(path.read_text()) if path.exists() else {}
    if "study_area" in allres:  # older single-area layout (Kristianstad)
        allres = {"kristianstad": allres}
    allres[place] = summary
    path.write_text(json.dumps(allres, indent=2, ensure_ascii=False))
    print(json.dumps(summary["study_area"], indent=2))
    return out


def summarise_ndr(out: Path, aoi_path) -> dict:
    """Study-area and per-watershed totals. InVEST writes export rasters in kg/ha/yr, so pixel values are
    multiplied by the pixel area in ha before summing."""
    from osgeo import gdal, ogr
    import geopandas as gpd
    gdal.UseExceptions()
    tmp = out / "aoi_3006.gpkg"
    gpd.read_file(aoi_path).to_crs(3006).dissolve().to_file(tmp)
    res = {"units": "kg per year; per-ha values are kg per ha per year", "study_area": {}}
    for key, f in (("n_total_export", "n_total_export.tif"), ("p_surface_export", "p_surface_export.tif")):
        d = gdal.Open(str(out / f))
        b = d.GetRasterBand(1)
        a = b.ReadAsArray().astype(float)
        ok = np.isfinite(a) & (a != b.GetNoDataValue())
        mem = gdal.GetDriverByName("MEM").Create("", d.RasterXSize, d.RasterYSize, 1, gdal.GDT_Byte)
        mem.SetGeoTransform(d.GetGeoTransform())
        mem.SetProjection(d.GetProjection())
        vec = ogr.Open(str(tmp))  # keep a reference, or the layer is freed before rasterising
        gdal.RasterizeLayer(mem, [1], vec.GetLayer(), burn_values=[1])
        m = ok & (mem.ReadAsArray() == 1)
        px_ha = abs(d.GetGeoTransform()[1] * d.GetGeoTransform()[5]) / 1e4
        total = float((a[m] * px_ha).sum())
        ha = float(m.sum() * px_ha)
        res["study_area"][key] = {"kg_per_year": round(total), "kg_per_ha": round(total / ha, 3), "ha": round(ha)}
    w = gpd.read_file(out / "watershed_results_ndr.gpkg")
    w["km2"] = w.area / 1e6
    if "ws_name" not in w.columns:
        names = gpd.read_file(out / "inputs" / "watersheds.gpkg")[["ws_id", "ws_name"]]
        w = w.merge(names, on="ws_id", how="left")
    res["watersheds"] = [{"ws_id": int(r.ws_id), "name": r.ws_name, "km2": round(r.km2, 1),
                          "n_total_export": round(float(r.n_total_export)),
                          "p_surface_export": round(float(r.p_surface_export), 1)} for r in w.itertuples()]
    return res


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
