"""Add Jordbruksverket field-block (jordbruksblock) columns to a 100 m grid.

Each block is a parcel registered for farm support, with a land-use type
(agoslag). The blocks are rasterised at 10 m on the grid's own cell edges and
the share of each farmland group is counted per 100 m cell.

Columns added (shares in percent of the cell, 0-100):
  farm_arable   arable land: Åker, Åkermark - permanent gräsmark, Åkermark - permanenta grödor
  farm_pasture  pasture: Bete
  farm_wetland  wetland blocks (Våtmark), often wetlands created with environmental payments
  farm_other    other block land: Övrig mark, Okänt
  farm_main     main group where blocks cover at least half the cell:
                1 arable, 2 pasture, 3 wetland, 4 other; 0 = not farmland

Usage:
  python add_farmland.py <grid.parquet> <Jordbruksblock.gpkg> [--out grid.parquet]
"""
import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.transform import from_origin

CELL, PIX = 100, 10
F = CELL // PIX

FARM_GROUPS = {1: "farm_arable", 2: "farm_pasture", 3: "farm_wetland", 4: "farm_other"}


def group_of(agoslag: str) -> int:
    t = (agoslag or "").strip().lower()
    if t.startswith("åker"):
        return 1
    if t == "bete":
        return 2
    if t == "våtmark":
        return 3
    return 4


def main(grid_path, blocks_path, out=None):
    df = pd.read_parquet(grid_path)
    first = df.iloc[0]
    x0 = first["x"] - (first["col"] + 0.5) * CELL
    y0 = first["y"] + (first["row"] + 0.5) * CELL
    nr, nc = int(df["row"].max()) + 1, int(df["col"].max()) + 1
    transform = from_origin(x0, y0, PIX, PIX)

    blocks = gpd.read_file(blocks_path).to_crs(3006)
    blocks["grp"] = blocks["agoslag"].map(group_of)
    print("Block types:", blocks.groupby("agoslag")["grp"].first().to_dict())
    pix = rasterize(((g, v) for g, v in zip(blocks.geometry, blocks["grp"])),
                    out_shape=(nr * F, nc * F), transform=transform, fill=0, dtype="uint8")
    b = pix.reshape(nr, F, nc, F)
    rr, cc = df["row"].to_numpy(), df["col"].to_numpy()

    shares = []
    for code, col in FARM_GROUPS.items():
        s = (b == code).mean(axis=(1, 3)) * 100
        shares.append(s)
        df[col] = np.round(s[rr, cc]).astype("uint8")
    stack = np.stack(shares)
    main_code = np.where(stack.sum(axis=0) >= 50, stack.argmax(axis=0) + 1, 0).astype("uint8")
    df["farm_main"] = main_code[rr, cc]

    out = out or grid_path
    df.to_parquet(out, index=False)
    ha = {col: round(df[col].sum() / 100) for col in FARM_GROUPS.values()}
    print(f"{out}: {len(df):,} cells; block hectares inside the grid: {ha}")
    names = {0: "not farmland", 1: "arable", 2: "pasture", 3: "wetland", 4: "other"}
    print("cells by main farmland group:", df["farm_main"].map(names).value_counts().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("blocks", help="Jordbruksverket jordbruksblock GeoPackage")
    ap.add_argument("--out")
    a = ap.parse_args()
    main(a.grid, a.blocks, a.out)
