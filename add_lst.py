"""Add summer land surface temperature (Landsat 8 + 9) to a 100 m grid.

Inputs (both from the Earth Engine scripts in the project notes, June-August 2022-2026, 30 m):
  ndvie  LST from top-of-atmosphere brightness temperature with NDVI-based emissivity. Complete,
         but without atmospheric correction, so it reads a few degrees cool.
  usgs   (optional) the USGS Collection 2 surface temperature product. Atmospherically corrected,
         but with gaps where the ASTER emissivity dataset is missing.
When both are given, the NDVI-emissivity values are calibrated to the USGS scale with a linear fit on
pixels where both exist (one fit for the median, one for the 90th percentile). This keeps the complete
coverage and pattern of the first and the absolute level of the second.

The 30 m pixels are averaged to the grid's 100 m cells.

Columns added:
  lst_c       median summer surface temperature, °C (calibrated when usgs is given)
  lst_p90_c   90th percentile (hot clear days), °C
  lst_n       clear Landsat observations behind the median (mean over the cell)

Usage:
  python add_lst.py <grid.parquet> <LST_NDVIe.tif> [--usgs LST_usgs.tif] [--out grid.parquet]
"""
import argparse

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject

CELL = 100


def to_grid(src_path, band, transform, shape):
    dst = np.full(shape, np.nan, dtype="float32")
    with rasterio.open(src_path) as src:
        a = src.read(band).astype("float32")
        reproject(a, dst, src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                  dst_transform=transform, dst_crs="EPSG:3006", dst_nodata=np.nan,
                  resampling=Resampling.average)
    return dst


def calibrate(path_new, path_usgs, band):
    """Linear fit usgs = a + b * new on pixels where both exist."""
    with rasterio.open(path_new) as s:
        x = s.read(band).astype(float)
    with rasterio.open(path_usgs) as s:
        y = s.read(band).astype(float)
    if x.shape != y.shape:
        raise SystemExit("The two rasters must share the same grid")
    ok = np.isfinite(x) & np.isfinite(y)
    b, a = np.polyfit(x[ok], y[ok], 1)
    r = np.corrcoef(x[ok], y[ok])[0, 1]
    resid = y[ok] - (a + b * x[ok])
    return a, b, r, resid.std(), ok.mean()


def main(grid_path, ndvie_path, usgs_path=None, out=None):
    df = pd.read_parquet(grid_path)
    first = df.iloc[0]
    x0 = first["x"] - (first["col"] + 0.5) * CELL
    y0 = first["y"] + (first["row"] + 0.5) * CELL
    nr, nc = int(df["row"].max()) + 1, int(df["col"].max()) + 1
    transform, shape = from_origin(x0, y0, CELL, CELL), (nr, nc)
    rr, cc = df["row"].to_numpy(), df["col"].to_numpy()

    for band, col in ((1, "lst_c"), (2, "lst_p90_c"), (3, "lst_n")):
        v = to_grid(ndvie_path, band, transform, shape)[rr, cc]
        if usgs_path and band in (1, 2):
            a, b, r, sd, share = calibrate(ndvie_path, usgs_path, band)
            v = a + b * v
            print(f"  {col}: calibrated to USGS ST: usgs = {a:.2f} + {b:.3f} x ndvie "
                  f"(r = {r:.3f}, residual sd {sd:.2f} °C, fitted on {share:.0%} of pixels)")
        df[col] = v.astype("float32")

    out = out or grid_path
    df.to_parquet(out, index=False)
    land = df[df["cls"] != 11]
    print(f"{out}: {len(df):,} cells; missing lst_c: {df['lst_c'].isna().sum()}")
    print("  land median LST by class (°C):",
          land.groupby("cls")["lst_c"].median().round(1).to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("ndvie", help="LST GeoTIFF from brightness temperature with NDVI-based emissivity")
    ap.add_argument("--usgs", help="USGS Collection 2 ST GeoTIFF on the same 30 m grid, for calibration")
    ap.add_argument("--out")
    a = ap.parse_args()
    main(a.grid, a.ndvie, a.usgs, a.out)
