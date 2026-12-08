"""Add distance to the nearest public-transport station to a 100 m grid.

Input: an OpenStreetMap export (overpass-turbo GeoJSON) of stations. Cleaning:
  - ferry terminals are left out (cruise and sightseeing terminals, and commuter
    boats, which carry far fewer people than rail);
  - unnamed points are left out (mostly station buildings next to a named station);
  - points of the same type and name within 300 m are merged into one.
Each station is given a type:
  rail       railway station or halt with trains (pendeltåg, regional, long distance)
  metro      tunnelbana (station=subway)
  tram       light rail and tram (station=light_rail or tram, railway=tram_stop)
  bus        bus terminal (amenity=bus_station)

Writes:
  - column d_station_m (metres from each cell centre to the nearest station of any type) in the grid;
  - stations_<name>.geojson: the cleaned stations inside the municipality, for the map.

Stations just outside the municipality are not in the export, so cells near the
border may be closer to a station than d_station_m says.

Usage:
  python add_stations.py <grid.parquet> <STATIONS.geojson> <municipality.geojson> <stations_out.geojson> [--out grid.parquet]
"""
import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

MERGE_M = 300


def station_type(p: dict) -> str | None:
    get = lambda k: str(p.get(k) or "").lower()
    if get("amenity") == "ferry_terminal" or get("ferry") == "yes":
        return None
    if get("station") == "subway" or get("subway") == "yes":
        return "metro"
    if get("station") in ("light_rail", "tram") or get("railway") == "tram_stop" or get("light_rail") == "yes":
        return "tram"
    if get("railway") in ("station", "halt"):
        return "rail"
    if get("amenity") == "bus_station":
        return "bus"
    return None


def clean(stations: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    props = stations.drop(columns="geometry").to_dict("records")
    stations = stations.assign(type=[station_type(p) for p in props],
                               name=stations.get("name"))
    stations = stations[stations["type"].notna() & stations["name"].notna()].to_crs(3006)
    keep = []
    for (_, _), grp in stations.groupby(["type", "name"]):
        xy = np.c_[grp.geometry.x, grp.geometry.y]
        used = np.zeros(len(grp), bool)
        for i in range(len(grp)):
            if used[i]:
                continue
            near = np.hypot(*(xy - xy[i]).T) <= MERGE_M
            used |= near
            keep.append({"name": grp["name"].iloc[i], "type": grp["type"].iloc[i],
                         "x": xy[near, 0].mean(), "y": xy[near, 1].mean()})
    out = pd.DataFrame(keep)
    return gpd.GeoDataFrame(out[["name", "type"]], geometry=gpd.points_from_xy(out.x, out.y), crs=3006)


def main(grid_path, stations_path, muni_path, stations_out, out=None):
    df = pd.read_parquet(grid_path)
    raw = gpd.read_file(stations_path)
    st = clean(raw)
    muni = gpd.read_file(muni_path).to_crs(3006).union_all()
    st = st[st.within(muni.buffer(1))].reset_index(drop=True)
    if st.empty:
        raise SystemExit("No stations inside the municipality")

    tree = cKDTree(np.c_[st.geometry.x, st.geometry.y])
    d, _ = tree.query(np.c_[df["x"], df["y"]])
    df["d_station_m"] = d.astype("float32")
    out = out or grid_path
    df.to_parquet(out, index=False)
    st.sort_values(["type", "name"]).to_crs(4326).to_file(stations_out, driver="GeoJSON")

    print(f"{out}: {len(df):,} cells; {stations_out}: {len(st)} stations "
          f"(from {len(raw)} points in the export)")
    print("  by type:", st["type"].value_counts().to_dict())
    land = df[df["cls"] != 11]
    for km in (0.5, 1.0, 2.0):
        print(f"  land cells within {km} km of a station: {(land['d_station_m'] <= km * 1000).mean():.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("stations", help="overpass-turbo GeoJSON export")
    ap.add_argument("municipality")
    ap.add_argument("stations_out", help="cleaned stations for the map (GeoJSON)")
    ap.add_argument("--out")
    a = ap.parse_args()
    main(a.grid, a.stations, a.municipality, a.stations_out, a.out)
