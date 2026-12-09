"""Regression test (plan step 15): fixed scenarios must give the same results after any change, unless
the parameters or surrogates were deliberately updated. Then refresh the reference on purpose with
    python test_regression.py --update
and commit regression_reference.json together with the change, saying why in the commit message."""

import json
import sys
from pathlib import Path

import geopandas as gpd
import pytest
import shapely

import aoi
from grid import load_real_grid
from kpis import Accounting, compute_kpis
from scenarios import Levers, apply_levers

REF = Path(__file__).with_name("regression_reference.json")
CASES = {
    "kristianstad_default": ("kristianstad", "aoi_kristianstad_core.geojson", 12, Levers(demand=16000)),
    "kristianstad_green": ("kristianstad", "aoi_kristianstad_core.geojson", 12,
                           Levers(demand=16000, infill=80, canopy=30, roofs=40, wetland_ha=120)),
    "stockholm_default": ("stockholm", "aoi_stockholm_municipality.geojson", 60, Levers(demand=50000)),
}


def results(case) -> dict:
    place, area, radius, lv = CASES[case]
    geom = shapely.union_all(gpd.read_file(aoi.HERE / area).to_crs(3006).geometry.values)
    g = load_real_grid(aoi.HERE / f"grid_{place}.parquet", geom, radius)
    return {k.key: k.central for k in compute_kpis(g, apply_levers(g, lv), lv, Accounting(), ranges=False)}


@pytest.mark.parametrize("case", list(CASES))
def test_results_unchanged(case):
    ref = json.loads(REF.read_text())[case]
    now = results(case)
    for key, v in ref.items():
        assert now[key] == pytest.approx(v, rel=1e-6, abs=1e-6), f"{case}: {key} changed from {v} to {now[key]}"


if __name__ == "__main__" and "--update" in sys.argv:
    REF.write_text(json.dumps({c: results(c) for c in CASES}, indent=2))
    print("Updated", REF)
