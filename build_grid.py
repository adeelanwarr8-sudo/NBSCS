"""Build the 100 m analysis grid from NMD2023 v2.1 and the object height/cover layer.

Usage:
    python build_grid.py <nmd_base.tif> <cover_5_45.tif> <height_5_45.tif> <cover_0_5_5.tif> \
        <municipality.geojson> <out.parquet> [--centre LON LAT]

Inputs are NMD rasters clipped to a municipality (10 m, SWEREF 99 TM). The output has one row
per 100 m cell inside the municipality, with:
- the fraction of each harmonised pixel class (frac_*),
- a cell type (cls) using the app's class codes,
- tree-canopy cover, tree height and shrub cover (%, m),
- distances (m) to built-up cells, to water or wetland, and to the town centre.

Data: NMD2023 v2.1 and NMD2023 object height/cover v1.0, Naturvårdsverket (CC0).
"""

import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from scipy import ndimage

CELL = 100   # m
PIX = 10     # m
K = CELL // PIX

# --- NMD2023 v2.1 base layer -> harmonised pixel classes (product description, Bilaga 5) ---
PIXEL_CLASSES = ["building", "paved", "forest", "arable", "open_veg", "wetland", "water", "bare"]
NMD_TO_PIXEL = {
    51: "building",                      # Artificial surfaces, building
    52: "paved", 53: "paved",            # Artificial, not building; road/railway
    54: "bare",                          # Peat extraction
    411: "bare", 412: "bare", 413: "bare",
    3: "arable",
    61: "water", 62: "water",
}
NMD_TO_PIXEL.update({c: "forest" for c in [111, 112, 113, 114, 115, 116, 117, 118,
                                           121, 122, 123, 124, 125, 126, 127, 128, 23, 43]})
NMD_TO_PIXEL.update({c: "wetland" for c in [200, 211, 212, 213, 214, 215, 216, 217, 218,
                                            221, 222, 223, 224, 225, 226, 227, 228]})
NMD_TO_PIXEL.update({c: "open_veg" for c in [4211, 4212, 4213, 4221, 4222, 4223, 4231, 4232, 4233]})

# App class codes (grid.py)
DENSE, LOW, IND, GREEN, CANOPY, FOREST, ARABLE, GRASS, WET, WATER = 1, 2, 3, 5, 6, 7, 8, 9, 10, 11

# Object layers: code -> midpoint value (product description, tables 4 and 5). 255 = no object.
COVER_MID = {5: 2.5, 10: 7.5, 20: 15, 30: 25, 40: 35, 50: 45, 60: 55, 70: 65, 80: 75, 90: 85, 100: 95}
HEIGHT_MID = {10: 7.5, 15: 12.5, 20: 17.5, 25: 22.5, 30: 27.5, 45: 35}


def read(path):
    with rasterio.open(path) as r:
        return r.read(1), r.transform, r.nodata


def block_mean(arr, valid):
    """Mean of arr over each 10 x 10 block, counting only valid pixels."""
    h, w = arr.shape
    s = (arr * valid).reshape(h // K, K, w // K, K).sum(axis=(1, 3))
    n = valid.reshape(h // K, K, w // K, K).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan), n


def align(arr, transform, fill):
    """Pad the raster so it starts and ends on 100 m grid lines."""
    x0, y0 = transform.c, transform.f
    gx0, gy0 = np.floor(x0 / CELL) * CELL, np.ceil(y0 / CELL) * CELL
    left, top = int(round((x0 - gx0) / PIX)), int(round((gy0 - y0) / PIX))
    h, w = arr.shape
    H, W = int(np.ceil((top + h) / K) * K), int(np.ceil((left + w) / K) * K)
    out = np.full((H, W), fill, dtype=arr.dtype)
    out[top:top + h, left:left + w] = arr
    return out, gx0, gy0


def main(a):
    base, tr, nod = read(a.base)
    base, gx0, gy0 = align(base, tr, nod)
    layers = {}
    for key, path in [("cover", a.cover), ("height", a.height), ("shrub", a.shrub)]:
        arr, t2, _ = read(path)
        assert (t2.c, t2.f) == (tr.c, tr.f) and arr.shape == read(a.base)[0].shape, f"{key} not aligned with base"
        layers[key] = align(arr, t2, 255)[0]
    H, W = base.shape[0] // K, base.shape[1] // K

    # Municipality mask on the 10 m raster
    muni = gpd.read_file(a.municipality).to_crs(3006)
    t10 = rasterio.transform.from_origin(gx0, gy0, PIX, PIX)
    inside = rasterize([(g, 1) for g in muni.geometry], out_shape=base.shape, transform=t10, dtype="uint8") == 1
    valid = inside & (base != nod)

    # Class fractions per cell
    frac = {}
    for name in PIXEL_CLASSES:
        codes = [c for c, n in NMD_TO_PIXEL.items() if n == name]
        frac[name], npix = block_mean(np.isin(base, codes).astype(np.float32), valid)
    unknown = sorted(set(np.unique(base[valid])) - set(NMD_TO_PIXEL))
    if unknown:
        print("WARNING: unmapped NMD codes", unknown)

    # Canopy, tree height, shrub cover (inside valid pixels; 255 = no object = 0 cover)
    cov = np.vectorize(COVER_MID.get, otypes=[np.float32])(layers["cover"], 0.0)
    canopy, _ = block_mean(cov, valid)
    shr = np.vectorize(COVER_MID.get, otypes=[np.float32])(layers["shrub"], 0.0)
    shrub, _ = block_mean(shr, valid)
    hv = layers["height"] != 255
    hgt = np.vectorize(HEIGHT_MID.get, otypes=[np.float32])(layers["height"], 0.0)
    height, _ = block_mean(hgt, valid & hv)

    share = npix / (K * K)
    cell_in = share >= 0.5

    # Cell type rules
    f = frac
    imp = f["building"] + f["paved"] + f["bare"]
    cls = np.zeros((H, W), dtype=np.int16)
    cls[(f["water"] >= 0.5)] = WATER
    built_dense = (imp >= 0.45) & (f["building"] >= 0.20)
    built_low = (imp >= 0.15) & (f["building"] >= 0.05) & ~built_dense
    paved = (imp >= 0.5) & ~built_dense & ~built_low
    rest = (cls == 0)
    cls[rest & built_dense] = DENSE
    cls[rest & built_low] = LOW
    cls[rest & paved] = IND
    built = np.isin(cls, (DENSE, LOW))
    d_built = ndimage.distance_transform_edt(~built) * CELL
    urban = d_built <= 200
    veg = np.stack([f["forest"], f["arable"], f["open_veg"], f["wetland"], f["water"]])
    dom = np.nan_to_num(veg, nan=-1).argmax(axis=0)
    todo = (cls == 0)
    cls[todo & (dom == 0)] = np.where(urban[todo & (dom == 0)], CANOPY, FOREST)
    cls[todo & (dom == 1)] = ARABLE
    cls[todo & (dom == 2)] = np.where(urban[todo & (dom == 2)], GREEN, GRASS)
    cls[todo & (dom == 3)] = WET
    cls[todo & (dom == 4)] = WATER
    cls[~cell_in] = 0

    wetwater = (f["water"] + f["wetland"] >= 0.3) & cell_in
    d_water = ndimage.distance_transform_edt(~wetwater) * CELL

    rows, cols = np.indices((H, W))
    x = gx0 + cols * CELL + CELL / 2
    y = gy0 - rows * CELL - CELL / 2
    if a.centre:
        cx, cy = gpd.GeoSeries.from_xy([a.centre[0]], [a.centre[1]], crs=4326).to_crs(3006).iloc[0].coords[0]
        d_centre = np.hypot(x - cx, y - cy)
    else:
        d_centre = np.full((H, W), np.nan)

    m = cell_in
    df = pd.DataFrame({
        "row": rows[m], "col": cols[m], "x": x[m], "y": y[m], "cls": cls[m], "share": share[m].round(3),
        **{f"frac_{k}": np.round(v[m], 3) for k, v in frac.items()},
        "canopy_pct": np.round(canopy[m], 1), "tree_h_m": np.round(height[m], 1), "shrub_pct": np.round(shrub[m], 1),
        "d_built_m": d_built[m].round(0), "d_water_m": d_water[m].round(0), "d_centre_m": d_centre[m].round(0),
    })
    df.attrs = {"origin_x": gx0, "origin_y": gy0, "cell": CELL, "crs": "EPSG:3006"}
    df.to_parquet(a.out, index=False)
    names = {DENSE: "dense", LOW: "low", IND: "industrial/paved", GREEN: "urban green", CANOPY: "canopy",
             FOREST: "forest", ARABLE: "arable", GRASS: "grass", WET: "wetland", WATER: "water"}
    print(f"{a.out}: {len(df):,} cells, origin ({gx0:.0f}, {gy0:.0f}), {H} x {W}")
    print(df["cls"].map(names).value_counts().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["base", "cover", "height", "shrub", "municipality", "out"]:
        p.add_argument(k)
    p.add_argument("--centre", nargs=2, type=float, metavar=("LON", "LAT"))
    main(p.parse_args())
