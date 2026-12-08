"""Fit the car-travel intercept per municipality (pipeline step; design document, Section 8.1).

For each municipality, loads the whole-municipality grid, computes the Ewing & Cervero shape of car
kilometres per resident (transport.shape) from SCB population, distance to the centre and distance to
the nearest station, and sets the intercept so that the resident-weighted mean equals the registered
car kilometres per resident (Kolada/Trafikanalys, 2024). Writes a_<municipality> into
transport_params.csv and prints a check table.

    python fit_vkt.py
"""

import csv

import numpy as np
import shapely

import aoi
import transport
from grid import load_real_grid

MUNICIPALITIES = {
    "stockholm": ("grid_stockholm.parquet", "aoi_stockholm_municipality.geojson"),
    "kristianstad": ("grid_kristianstad.parquet", "aoi_kristianstad_municipality.geojson"),
}


def boundary(path) -> shapely.Geometry:
    import geopandas as gpd
    g = gpd.read_file(path).to_crs(3006)
    return shapely.union_all(g.geometry.values)


def main() -> None:
    p = transport.central()
    fitted = {}
    print(f"{'municipality':14} {'target km':>10} {'model mean':>11} {'a':>8} "
          f"{'centre 10%':>11} {'outer 10%':>10}")
    for name, (grid_file, aoi_file) in MUNICIPALITIES.items():
        g = load_real_grid(aoi.HERE / grid_file, boundary(aoi.HERE / aoi_file))
        target = p[f"residents_per_car_km_{name}"]
        a = transport.fit_intercept(g, target, p)
        pop = transport.residents(g) * g.mask
        dc, ds = transport.distances_km(g)
        v = np.exp(a) * transport.shape(transport.density(pop, p), dc, ds, p)
        mean = float((pop * v).sum() / pop.sum())
        # Resident-weighted VKT for the most central and most outlying tenth of residents.
        live = pop > 0
        order = np.argsort(dc[live])
        cum = np.cumsum(pop[live][order]) / pop[live].sum()
        inner = order[cum <= 0.1]
        outer = order[cum >= 0.9]
        vi = float((pop[live][inner] * v[live][inner]).sum() / pop[live][inner].sum())
        vo = float((pop[live][outer] * v[live][outer]).sum() / pop[live][outer].sum())
        print(f"{name:14} {target:10.0f} {mean:11.0f} {a:8.4f} {vi:11.0f} {vo:10.0f}")
        fitted[f"a_{name}"] = a

    rows = list(csv.DictReader(open(transport.PARAMS_CSV, newline="", encoding="utf-8")))
    for r in rows:
        if r["key"] in fitted:
            v = f"{fitted[r['key']]:.5f}"
            r["low"] = r["central"] = r["high"] = v
    with open(transport.PARAMS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Written to", transport.PARAMS_CSV.name)


if __name__ == "__main__":
    main()
