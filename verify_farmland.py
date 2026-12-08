"""Check the farmland module against a direct GIS overlay (pipeline step; plan step 6, "Done when").

For a scenario, the cells built on and the cells restored to wetland are written as 100 m squares and
intersected with the original Jordbruksverket field-block polygons with geopandas. The block hectares
found this way are compared with what farmland.py reports from the grid (blocks rasterised at 10 m).
The squares and the overlay are also saved to a GeoPackage so the check can be repeated in QGIS.

    python verify_farmland.py <Jordbruksblock.gpkg> <grid.parquet> <study_area.geojson> [--out check.gpkg]

Runs two scenarios: the default levers and all growth at the edge (no infill, no restriction).
"""

import argparse

import geopandas as gpd
import numpy as np
import shapely

import farmland
from add_farmland import group_of
from grid import WET, load_real_grid
from scenarios import Levers, apply_levers

SCENARIOS = {"default": Levers(), "all_edge": Levers(infill=0, restrict=0)}


def squares(grid, mask) -> gpd.GeoDataFrame:
    r, c = np.nonzero(mask)
    x0 = grid.x0 + c * grid.cell
    y1 = grid.y0 - r * grid.cell
    geoms = shapely.box(x0, y1 - grid.cell, x0 + grid.cell, y1)
    return gpd.GeoDataFrame({"row": r, "col": c}, geometry=geoms, crs=3006)


def overlay_ha(cells: gpd.GeoDataFrame, blocks: gpd.GeoDataFrame) -> dict:
    if cells.empty:
        return {"arable": 0.0, "pasture": 0.0}, cells
    ov = gpd.overlay(cells, blocks, how="intersection", keep_geom_type=True)
    ov["ha"] = ov.area / 1e4
    by = ov.groupby("group")["ha"].sum()
    return {"arable": float(by.get(1, 0.0)), "pasture": float(by.get(2, 0.0))}, ov


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("blocks")
    ap.add_argument("grid")
    ap.add_argument("area")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    area = shapely.union_all(gpd.read_file(a.area).to_crs(3006).geometry.values)
    g = load_real_grid(a.grid, area)
    blocks = gpd.read_file(a.blocks).to_crs(3006)
    col = next(c for c in blocks.columns if c.lower() == "agoslag")
    blocks["group"] = blocks[col].map(group_of)
    blocks = blocks[blocks["group"].isin((1, 2))][["group", "geometry"]]
    blocks = blocks[blocks.intersects(shapely.box(*area.bounds))]
    # Dissolve per group so overlapping or touching blocks are not counted twice.
    blocks = blocks.dissolve(by="group").reset_index()

    print(f"{'scenario':9} {'what':8} {'group':8} {'module ha':>10} {'overlay ha':>11} {'diff %':>7}")
    worst = 0.0
    for name, lv in SCENARIOS.items():
        sc = apply_levers(g, lv)
        r = farmland.evaluate(g, sc.cls, sc.edge_mask)
        wet = (sc.cls == WET) & (g.cls != WET)
        for what, mask, mod in (("built on", sc.edge_mask, (r.arable_ha, r.pasture_ha)),
                                ("wetland", wet, (r.wet_arable_ha, r.wet_pasture_ha))):
            cells = squares(g, mask)
            ov, layer = overlay_ha(cells, blocks)
            for grp, m in zip(("arable", "pasture"), mod):
                o = ov[grp]
                d = 100 * (m - o) / o if o >= 1 else 0.0
                if o >= 1:
                    worst = max(worst, abs(d))
                print(f"{name:9} {what:8} {grp:8} {m:10.2f} {o:11.2f} {d:7.2f}")
            if a.out and not cells.empty:
                cells.to_file(a.out, layer=f"{name}_{what.replace(' ', '_')}_cells")
                if not layer.empty:
                    layer.to_file(a.out, layer=f"{name}_{what.replace(' ', '_')}_overlay")
    print(f"Largest difference: {worst:.2f}%")


if __name__ == "__main__":
    main()
