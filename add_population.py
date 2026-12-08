"""Add SCB population (statistik på rutor, 1 km squares) to a 100 m grid.

Each 1 km square's residents are spread over the 100 m cells inside it, in
proportion to a residential weight:
  - building share of the cell (NMD), times 1.0 for dense or low-density
    built-up cells and 0.1 for other cells (industry, farms, green areas);
  - if a square has residents but no buildings in the grid, its land cells share
    them equally.
A square on the municipal border also counts people living in the
neighbouring municipality, so its counts are scaled by the share of the square
that lies inside the municipality (area share, from the full square rebuilt
from its SCB id, rutid_scb = x and y of its lower-left corner). For Stockholm
this gives 989,489 residents against SCB's municipal total of 999,239 for
31 December 2025 (-1.0%); without it the border squares add about 120,000.

Every group is spread with the same weights, so the age and sex mix is assumed
uniform within a square. SCB perturbs small counts to protect privacy, so the
groups do not always add up to the total; each group is used as published.

Columns added (residents per cell, float):
  pop_total, pop_women, pop_men, pop_0_4, pop_65plus, pop_80plus

Usage:
  python add_population.py <grid.parquet> <BEFOLKNING.gpkg> <municipality.geojson> [--out grid.parquet]
"""
import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

CELL = 100
DENSE, LOW, WATER = 1, 2, 11

GROUPS = {
    "pop_total": ["beftotalt"],
    "pop_women": ["kvinna"],
    "pop_men": ["man"],
    "pop_0_4": ["ald0_4"],
    "pop_65plus": ["ald65_69", "ald70_74", "ald75_79", "ald80_84", "ald85_89", "ald90_94",
                   "ald95_99", "ald100w"],
    "pop_80plus": ["ald80_84", "ald85_89", "ald90_94", "ald95_99", "ald100w"],
}


def main(grid_path, pop_path, muni_path, out=None):
    df = pd.read_parquet(grid_path)
    sq = gpd.read_file(pop_path)
    sq = sq.drop_duplicates("rutid_scb")
    ids = sq["rutid_scb"].astype(str).str.zfill(13)
    sq["sx"] = ids.str[:6].astype(int)
    sq["sy"] = ids.str[6:].astype(int)
    size = sq["rutstorl"].astype(int)
    if (size != 1000).any():
        raise SystemExit("Only 1 km squares are supported")
    muni = gpd.read_file(muni_path).to_crs(3006).union_all()
    full = gpd.GeoSeries([box(x, y, x + 1000, y + 1000) for x, y in zip(sq["sx"], sq["sy"])], crs=3006)
    sq["share_in"] = (full.intersection(muni).area / 1e6).clip(0, 1).to_numpy()

    # Which 1 km square each 100 m cell falls in (cell centres are never on a square edge).
    df["sx"] = (np.floor(df["x"] / 1000) * 1000).astype(int)
    df["sy"] = (np.floor(df["y"] / 1000) * 1000).astype(int)

    frac_b = df["frac_building"].fillna(0).to_numpy()
    resid = np.isin(df["cls"].to_numpy(), (DENSE, LOW))
    df["_w"] = frac_b * np.where(resid, 1.0, 0.1)
    df["_land"] = (df["cls"] != WATER).astype(float)

    tot_w = df.groupby(["sx", "sy"])["_w"].transform("sum")
    tot_land = df.groupby(["sx", "sy"])["_land"].transform("sum")
    weight = np.where(tot_w > 0, df["_w"] / tot_w.replace(0, np.nan),
                      np.where(tot_land > 0, df["_land"] / tot_land.replace(0, np.nan), 0))
    df["_wt"] = np.nan_to_num(weight)

    counts = sq[["sx", "sy"]].copy()
    for col, src in GROUPS.items():
        counts[col] = sq[src].fillna(0).sum(axis=1).astype(float) * sq["share_in"]
    df = df.drop(columns=[c for c in GROUPS if c in df.columns]).merge(counts, on=["sx", "sy"], how="left")
    for col in GROUPS:
        df[col] = (df[col].fillna(0) * df["_wt"]).astype("float32")

    # Squares whose residents found no cell (e.g. square only touches the grid at water).
    placed = df.groupby(["sx", "sy"])["_wt"].sum()
    lost = counts.set_index(["sx", "sy"])["pop_total"]
    lost = lost[~lost.index.isin(placed[placed > 0].index)]
    df = df.drop(columns=["sx", "sy", "_w", "_land", "_wt"])

    out = out or grid_path
    df.to_parquet(out, index=False)
    print(f"{out}: {len(df):,} cells")
    print(f"  SCB squares: {len(sq):,}, residents in file: {sq['beftotalt'].sum():,.0f}, "
          f"inside the municipality (area-scaled): {counts['pop_total'].sum():,.0f}, "
          f"placed on cells: {df['pop_total'].sum():,.0f}, not placed: {lost.sum():,.0f} "
          f"in {len(lost)} squares")
    print("  groups placed:", {c: round(float(df[c].sum())) for c in GROUPS})
    print(f"  cells with residents: {(df['pop_total'] > 0).sum():,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("population", help="SCB befolkning på rutor GeoPackage (1 km, SWEREF 99 TM)")
    ap.add_argument("municipality", help="municipal boundary, to scale the border squares")
    ap.add_argument("--out")
    a = ap.parse_args()
    main(a.grid, a.population, a.municipality, a.out)
