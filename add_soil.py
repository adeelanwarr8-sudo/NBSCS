"""Add SGU soil-type columns to a 100 m grid built by build_grid.py.

Source: SGU Jordarter 1:25 000-1:100 000 (CC0), layer GRUNDLAGER (the soil at
about 0.5 m depth), plus the optional YTLAGER layer (a thin surface layer, such
as thin peat over mineral soil).

The soil polygons are rasterised at 10 m on the grid's own cell edges, then the
share of each soil group is counted per 100 m cell.

Columns added (shares in percent of the cell, 0-100):
  soil_peat, soil_gyttja, soil_clay, soil_alluvium, soil_sand, soil_till,
  soil_rock, soil_fill, soil_water, soil_other, soil_unmapped, peat_thin
  soil_main   dominant soil group code (see SOIL_GROUPS; 0 = not mapped)
  organic     True when peat + gyttja cover at least half the cell
  soil_maptype  SGU survey method (karttyp) covering most of the cell: 2 = field survey 1:25 000
                (about 25 m position error), 3 = image interpretation 1:50 000, 4 = field survey
                1:50 000 (50-75 m), 5 = image interpretation 1:100 000 (100-200 m); 0 = none

Grouping follows the full list of soil names in SGU's product description
(Jordarter 1:25 000-1:100 000, version 2.1). The grundlager layer is the soil at
about 0.5 m depth that is well over 0.5 m thick, so its peat is deep peat; peat
thinner than about 0.5 m is in ytlager and goes to peat_thin.

Usage:
  python add_soil.py <grid.parquet> <GRUNDLAGER.gpkg> [--surface YTLAGER.gpkg] [--out grid.parquet]
"""
import argparse
import re

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.transform import from_origin

CELL, PIX = 100, 10
F = CELL // PIX

# Code, column, label. The order of the rules in group_of() matters.
SOIL_GROUPS = {
    1: ("soil_peat", "Peat"),
    2: ("soil_gyttja", "Gyttja and organic clay"),
    3: ("soil_clay", "Clay and silt"),
    4: ("soil_alluvium", "Alluvial sediment"),
    5: ("soil_sand", "Sand, gravel and stones"),
    6: ("soil_till", "Till"),
    7: ("soil_rock", "Bedrock"),
    8: ("soil_fill", "Fill"),
    9: ("soil_water", "Water"),
    10: ("soil_other", "Other or unclassified soil"),
}


def group_of(text: str) -> int:
    """Map an SGU soil name (jg2_tx) to a soil group code; 0 = not mapped."""
    t = (text or "").lower()
    rules = [
        (r"torv", 1),                       # Torv, Kärrtorv, Mossetorv, "Torv, tidvis under vatten"
        (r"gyttj", 2),                      # Gyttja, Gyttjelera, Bleke och kalkgyttja
        (r"^vatten$", 9),                   # open water only, not "... tidvis under vatten"
        (r"fyllning", 8),
        (r"berg|diabas|skålla", 7),         # Urberg, Berg, Rösberg, Sedimentärt berg, diabas, skålla
        (r"morän", 6),                      # all tills, including clayey till (moränlera)
        (r"oklass|glaciär|kalktuff|skaljord|talus|flytjord|slamström|^vittringsjord$", 10),
        (r"sväm|älvsediment", 4),           # alluvium (not isälvssediment, which is glaciofluvial)
        (r"lera|silt", 3),
        (r"sand|grus|isälv|klapper|sten|block|svall", 5),
    ]
    for pattern, code in rules:
        if re.search(pattern, t):
            return code
    return 0


def main(grid_path, base_path, surface_path=None, out=None):
    df = pd.read_parquet(grid_path)
    first = df.iloc[0]
    x0 = first["x"] - (first["col"] + 0.5) * CELL
    y0 = first["y"] + (first["row"] + 0.5) * CELL
    nr, nc = int(df["row"].max()) + 1, int(df["col"].max()) + 1
    transform = from_origin(x0, y0, PIX, PIX)
    shape = (nr * F, nc * F)

    soil = gpd.read_file(base_path).to_crs(3006)
    soil["grp"] = soil["jg2_tx"].map(group_of)
    unknown = sorted(soil.loc[soil["grp"] == 0, "jg2_tx"].dropna().unique())
    if unknown:
        print("Not grouped (left as not mapped):", unknown)
    pix = rasterize(((g, v) for g, v in zip(soil.geometry, soil["grp"]) if v > 0),
                    out_shape=shape, transform=transform, fill=0, dtype="uint8")

    rr, cc = df["row"].to_numpy(), df["col"].to_numpy()
    blocks = pix.reshape(nr, F, nc, F)
    shares = {}
    for code, (col, _) in SOIL_GROUPS.items():
        share = (blocks == code).mean(axis=(1, 3)) * 100
        shares[col] = share
        df[col] = np.round(share[rr, cc]).astype("uint8")
    unmapped = (blocks == 0).mean(axis=(1, 3)) * 100
    df["soil_unmapped"] = np.round(unmapped[rr, cc]).astype("uint8")

    stack = np.stack([unmapped] + [shares[SOIL_GROUPS[k][0]] for k in sorted(SOIL_GROUPS)])
    main_code = stack.argmax(axis=0).astype("uint8")  # 0 = not mapped, else group code
    df["soil_main"] = main_code[rr, cc]
    df["organic"] = (df["soil_peat"].astype(int) + df["soil_gyttja"].astype(int)) >= 50

    # Survey method per cell (most of the cell), for the Method tab and uncertainty.
    kt = rasterize(((g, int(v)) for g, v in zip(soil.geometry, soil["karttyp"]) if v == v),
                   out_shape=shape, transform=transform, fill=0, dtype="uint8").reshape(nr, F, nc, F)
    counts = np.stack([(kt == k).sum(axis=(1, 3)) for k in range(6)])
    df["soil_maptype"] = counts.argmax(axis=0).astype("uint8")[rr, cc]

    if surface_path:
        surf = gpd.read_file(surface_path).to_crs(3006)
        surf = surf[surf["jy1_tx"].fillna("").str.lower().str.contains("torv")]
        thin = rasterize(((g, 1) for g in surf.geometry), out_shape=shape, transform=transform,
                         fill=0, dtype="uint8")
        share = thin.reshape(nr, F, nc, F).mean(axis=(1, 3)) * 100
        df["peat_thin"] = np.round(share[rr, cc]).astype("uint8")
    else:
        df["peat_thin"] = np.uint8(0)

    out = out or grid_path
    df.to_parquet(out, index=False)
    land = df[df["cls"] != 11]
    print(f"{out}: {len(df):,} cells; land cells by main soil group:")
    names = {0: "not mapped", **{k: v[1] for k, v in SOIL_GROUPS.items()}}
    print(land["soil_main"].map(names).value_counts().to_string())
    print("survey method (karttyp), cells:", df["soil_maptype"].value_counts().sort_index().to_dict())
    print(f"organic-soil cells: {int(df['organic'].sum()):,}; cells with thin surface peat: "
          f"{int((df['peat_thin'] > 0).sum()):,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("base", help="SGU GRUNDLAGER GeoPackage")
    ap.add_argument("--surface", help="SGU YTLAGER GeoPackage (optional)")
    ap.add_argument("--out")
    a = ap.parse_args()
    main(a.grid, a.base, a.surface, a.out)
