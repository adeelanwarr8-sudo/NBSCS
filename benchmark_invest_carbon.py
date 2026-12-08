"""Benchmark the carbon module's stock against the InVEST Carbon model (plan step 4).

Writes the study area's land-cover raster (100 m, SWEREF 99 TM) and the pool table that carbon.py
uses, runs InVEST Carbon on them, and compares the total stock with carbon.py. They must agree
within 0.1%.

Needs InVEST (natcap.invest, Apache-2.0), which needs GDAL. Run on your own computer, not on
Streamlit Cloud, for example:
    conda create -n invest -c conda-forge python=3.12 natcap.invest pandas pyarrow geopandas
    conda activate invest
    python benchmark_invest_carbon.py Kristianstad
    python benchmark_invest_carbon.py Stockholm
"""
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

import aoi
import carbon
from grid import load_real_grid

RADIUS = {"Kristianstad": 12, "Stockholm": 60}


def main(name: str) -> None:
    study = aoi.preset(name)
    grid = load_real_grid(aoi.HERE / f"grid_{name.lower()}.parquet", study.geometry, RADIUS[name])
    ours = carbon.evaluate(grid, grid.cls).stock_base_tc
    table = carbon.pool_table(grid)

    work = Path(tempfile.mkdtemp(prefix="invest_carbon_"))
    lulc = work / "lulc.tif"
    data = np.where(grid.mask, grid.cls, 0).astype("int16")
    with rasterio.open(lulc, "w", driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                       dtype="int16", crs="EPSG:3006", nodata=0,
                       transform=from_origin(grid.x0, grid.y0, grid.cell, grid.cell)) as dst:
        dst.write(data, 1)
    pools_csv = work / "carbon_pools.csv"
    with open(pools_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["lucode", "c_above", "c_below", "c_soil", "c_dead"])
        w.writeheader()
        for r in table:
            w.writerow({k: r[k] for k in w.fieldnames})

    from natcap.invest import carbon as invest_carbon
    args = {"workspace_dir": str(work / "ws"), "carbon_pools_path": str(pools_csv),
            "calc_sequestration": False, "do_valuation": False, "do_redd": False}
    # The current-landscape argument was renamed in InVEST 3.14.
    for key in ("lulc_bas_path", "lulc_cur_path"):
        try:
            invest_carbon.execute({**args, key: str(lulc)})
            break
        except (KeyError, ValueError, TypeError):
            continue
    out = sorted((work / "ws").rglob("*c_storage*bas*.tif")) or sorted((work / "ws").rglob("tot_c_cur*.tif"))
    with rasterio.open(out[0]) as src:
        a = src.read(1).astype(float)
        if src.nodata is not None:
            a[a == src.nodata] = 0
    theirs = float(np.nansum(a))      # InVEST writes Mg C per pixel
    diff = (theirs - ours) / ours * 100
    print(f"{name}: carbon.py {ours:,.0f} t C, InVEST {theirs:,.0f} t C, difference {diff:+.3f}%")
    print("PASS" if abs(diff) <= 0.1 else "FAIL: check the pool table and pixel area")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Kristianstad")
