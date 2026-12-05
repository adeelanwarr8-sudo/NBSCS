"""Rebuild aoi_kristianstad_core.geojson from official boundaries.

Core = SCB urban area Kristianstad (tätort 1290TC112, 2025) + BUFFER_M,
       united with the Helge å Ramsar site (RAMSAR_ID 16, Naturvårdsverket),
       clipped to Kristianstad municipality (SCB), holes filled.

Usage: python make_kristianstad_core.py <tatort.geojson> <RAMSAR.shp> <kristianstad_municipality.geojson>
"""
import sys

import geopandas as gpd
from shapely.geometry import Polygon
from shapely.ops import unary_union

BUFFER_M = 2000


def main(tatort_path, ramsar_path, municipality_path, out="aoi_kristianstad_core.geojson"):
    city = gpd.read_file(tatort_path).to_crs(3006)
    city = city[city["kod"] == "1290TC112"] if "kod" in city.columns else city
    ramsar = gpd.read_file(ramsar_path).to_crs(3006)
    ramsar = ramsar[ramsar["RAMSAR_ID"] == 16]
    muni = gpd.read_file(municipality_path).to_crs(3006).geometry.union_all()
    core = unary_union([city.geometry.union_all().buffer(BUFFER_M), ramsar.geometry.union_all()]).intersection(muni)
    core = unary_union([Polygon(p.exterior) for p in getattr(core, "geoms", [core])])
    gpd.GeoDataFrame({"name": ["Kristianstad core"],
                      "definition": [f"SCB urban area 2025 (1290TC112) + {BUFFER_M // 1000} km buffer, "
                                     "union Helge å Ramsar site (ID 16), clipped to municipality"]},
                     geometry=[core], crs=3006).to_crs(4326).to_file(out)
    print(f"{out}: {core.area / 1e6:.1f} km²")


if __name__ == "__main__":
    main(*sys.argv[1:4])
