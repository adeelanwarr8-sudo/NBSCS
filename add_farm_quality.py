"""Add a soil-based farmland quality indicator to a 100 m grid.

Source: DSMS 2025, the digital soil map of arable land (Digitala åkermarkskartan), SLU, CC-BY 4.0:
predicted clay, sand and organic matter in the topsoil (0-20 cm) of arable land, 20 m.
Cite: Piikki, K., Söderström, M. 2019. Digital soil mapping of arable land in Sweden - Validation of
performance at multiple scales. Geoderma 352, 342-350.

The official arable-land classification (åkermarksklassning, 1-10) exists only as a 1970s map, so
this indicator stands in for it. It is not the official classification.

Each 20 m pixel gets a USDA texture class from its clay, sand and silt content, and a level:
  1 High    loam, silt loam, clay loam, silty clay loam, sandy clay loam: good water holding and
            workability
  2 Medium  sandy loam, silt, sandy clay, silty clay, and clay up to 60% clay
  3 Lower   loamy sand and sand (drought-prone), clay over 60% (hard to work), and organic soils
            (DSMS organic flag: 20% organic matter or more; productive but large CO2 sources when
            drained and cultivated, so the carbon module treats them separately)
Organic matter content is not used to raise or lower a level, because SLU notes its predictions are
quite uncertain.

Columns added:
  fq_high, fq_med, fq_low   share (%) of the cell's mapped pixels at each level
  fq_weight   mean loss weight of the mapped pixels (High 1.0, Medium 0.7, Lower 0.4); NaN where unmapped
  fq_class    level of most of the mapped pixels (1-3; 0 = not mapped)
  clay_pct, sand_pct, som_pct   cell means of the mapped pixels
  organic_farm_pct   share (%) of mapped pixels flagged as organic soil

Usage:
  python add_farm_quality.py <grid.parquet> <LER.tif> <SAND.tif> <ORGANISK.tif> <ORGANISK_KLASSER.tif> [--out grid.parquet]
"""
import argparse

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject

CELL, PIX = 100, 20
F = CELL // PIX
WEIGHT = {1: 1.0, 2: 0.7, 3: 0.4}


def usda(clay, sand, silt):
    """USDA texture class names for arrays of percentages (NaN where any input is missing)."""
    out = np.full(clay.shape, "", dtype=object)
    rules = [
        ("sand", silt + 1.5 * clay < 15),
        ("loamy sand", (silt + 1.5 * clay >= 15) & (silt + 2 * clay < 30)),
        ("sandy clay loam", (clay >= 20) & (clay < 35) & (silt < 28) & (sand > 45)),
        ("sandy loam", ((clay >= 7) & (clay < 20) & (sand > 52) & (silt + 2 * clay >= 30))
         | ((clay < 7) & (silt < 50) & (silt + 2 * clay >= 30))),
        ("loam", (clay >= 7) & (clay < 27) & (silt >= 28) & (silt < 50) & (sand <= 52)),
        ("silt", (silt >= 80) & (clay < 12)),
        ("silt loam", ((silt >= 50) & (clay >= 12) & (clay < 27)) | ((silt >= 50) & (silt < 80) & (clay < 12))),
        ("clay loam", (clay >= 27) & (clay < 40) & (sand > 20) & (sand <= 45)),
        ("silty clay loam", (clay >= 27) & (clay < 40) & (sand <= 20)),
        ("sandy clay", (clay >= 35) & (sand > 45)),
        ("silty clay", (clay >= 40) & (silt >= 40)),
        ("clay", (clay >= 40) & (sand <= 45) & (silt < 40)),
    ]
    valid = np.isfinite(clay) & np.isfinite(sand)
    for name, m in rules:
        out[valid & m & (out == "")] = name
    return out


def level(tex, clay, organic):
    lev = np.zeros(tex.shape, dtype=np.uint8)
    lev[np.isin(tex, ["loam", "silt loam", "clay loam", "silty clay loam", "sandy clay loam"])] = 1
    lev[np.isin(tex, ["sandy loam", "silt", "sandy clay", "silty clay", "clay"])] = 2
    lev[np.isin(tex, ["loamy sand", "sand"]) | ((tex == "clay") & (clay > 60))] = 3
    lev[organic == 1] = 3
    return lev


def read(path, transform, shape):
    """Read a 20 m raster onto the grid's 20 m sub-grid (nearest), with nodata as NaN."""
    dst = np.full(shape, np.nan, dtype="float32")
    with rasterio.open(path) as src:
        a = src.read(1).astype("float32")
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
        reproject(a, dst, src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                  dst_transform=transform, dst_crs="EPSG:3006", dst_nodata=np.nan,
                  resampling=Resampling.nearest)
    return dst


def main(grid_path, ler, sand, organisk, som, out=None):
    df = pd.read_parquet(grid_path)
    first = df.iloc[0]
    x0 = first["x"] - (first["col"] + 0.5) * CELL
    y0 = first["y"] + (first["row"] + 0.5) * CELL
    nr, nc = int(df["row"].max()) + 1, int(df["col"].max()) + 1
    transform, shape = from_origin(x0, y0, PIX, PIX), (nr * F, nc * F)

    clay = read(ler, transform, shape)
    sa = read(sand, transform, shape)
    org = read(organisk, transform, shape)
    sm = read(som, transform, shape)
    silt = 100 - clay - sa
    tex = usda(clay, sa, silt)
    lev = level(tex, clay, org)
    mapped = (lev > 0)

    def block(a):
        return a.reshape(nr, F, nc, F)

    n = block(mapped).sum(axis=(1, 3)).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = {k: block(lev == k).sum(axis=(1, 3)) / n * 100 for k in (1, 2, 3)}
        w = sum(shares[k] / 100 * WEIGHT[k] for k in (1, 2, 3))
        mean = lambda a: np.nansum(block(np.where(mapped, a, np.nan)), axis=(1, 3)) / n
        clay_m, sand_m, som_m = mean(clay), mean(sa), mean(sm)
        org_pct = block(mapped & (org == 1)).sum(axis=(1, 3)) / n * 100
    cls = np.stack([shares[1], shares[2], shares[3]]).argmax(axis=0) + 1
    cls = np.where(n > 0, cls, 0)

    rr, cc = df["row"].to_numpy(), df["col"].to_numpy()
    for name, a in (("fq_high", shares[1]), ("fq_med", shares[2]), ("fq_low", shares[3]),
                    ("fq_weight", w), ("clay_pct", clay_m), ("sand_pct", sand_m), ("som_pct", som_m),
                    ("organic_farm_pct", org_pct)):
        df[name] = a[rr, cc].astype("float32")
    df["fq_class"] = cls[rr, cc].astype("uint8")

    out = out or grid_path
    df.to_parquet(out, index=False)
    t, c = np.unique(tex[mapped], return_counts=True)
    print(f"{out}: {len(df):,} cells; mapped 20 m pixels: {mapped.sum():,}")
    print("  texture classes (share of mapped pixels):",
          {k: f"{v / c.sum():.0%}" for k, v in sorted(zip(t, c), key=lambda z: -z[1])})
    print("  levels:", {n_: f"{(lev[mapped] == k).mean():.0%}" for k, n_ in ((1, 'High'), (2, 'Medium'), (3, 'Lower'))},
          f"(of which organic {(org[mapped] == 1).mean():.0%})")
    farm = df[df["farm_arable"] >= 50] if "farm_arable" in df else df
    print("  arable cells by class:", farm["fq_class"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("ler")
    ap.add_argument("sand")
    ap.add_argument("organisk")
    ap.add_argument("som", help="ORGANISK_KLASSER (organic matter, %)")
    ap.add_argument("--out")
    a = ap.parse_args()
    main(a.grid, a.ler, a.sand, a.organisk, a.som, a.out)
