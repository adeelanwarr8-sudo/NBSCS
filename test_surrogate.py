"""Tests for the InVEST surrogates and exports (run: python -m pytest test_surrogate.py)."""

import json

import geopandas as gpd
import numpy as np
import pytest
import shapely

import aoi
import exports
import surrogate
from grid import load_real_grid
from kpis import Accounting, compute_kpis
from scenarios import Levers, apply_levers

AREAS = {"kristianstad": ("aoi_kristianstad_core.geojson", 12), "stockholm": ("aoi_stockholm_municipality.geojson", 60)}


def grid_for(place):
    f, r = AREAS[place]
    geom = shapely.union_all(gpd.read_file(aoi.HERE / f).to_crs(3006).geometry.values)
    return load_real_grid(aoi.HERE / f"grid_{place}.parquet", geom, r)


@pytest.fixture(scope="module", params=list(AREAS))
def g(request):
    return grid_for(request.param)


def test_bundle_covers_preset(g):
    b = surrogate.bundle(g)
    assert b is not None
    assert b.covered.sum() >= 0.95 * g.mask.sum()


def test_baseline_predicts_baseline(g):
    b = surrogate.bundle(g)
    maps = surrogate.predict(g, g.cls, 0, b)
    for t in surrogate.TARGETS:
        assert np.allclose(np.nan_to_num(maps[t]), np.nan_to_num(b.static[t]))


def test_test_scores_recorded(g):
    m = surrogate.metrics(g.place)
    assert m and m["scenarios_test"] >= 5
    for t in surrogate.TARGETS:
        assert m["targets"][t]["cell_r2"] > 0.5


def test_wetlands_reduce_nitrogen(g):
    lv = Levers(demand=0, canopy=0, roofs=0, wetland_ha=150)
    k = {x.key: x for x in compute_kpis(g, apply_levers(g, lv), lv, Accounting(), ranges=False)}
    assert k["nexp"].central < 0 and k["nexp"].method == "Emulated"


def test_settings_round_trip():
    lv = Levers(infill=35, canopy=10, corridor=(5, 6, 7))
    s = exports.settings_dict("Kristianstad", 180.0, False, lv, Accounting())
    levers, acc = exports.parse_settings(json.dumps(s).encode())
    assert Levers(**levers) == lv and acc["ev_share"] == 60


def test_geopackage_and_pdf():
    g = grid_for("kristianstad")
    lv = Levers()
    sc = apply_levers(g, lv)
    gpkg = exports.geopackage(g, sc, lv)
    assert gpkg[:16].startswith(b"SQLite format 3")
    kp = compute_kpis(g, sc, lv, Accounting(), ranges=False)
    pdf = exports.summary_pdf(g, sc, lv, kp, exports.settings_dict("Kristianstad", 180, False, lv, Accounting()), "Kristianstad")
    assert pdf[:4] == b"%PDF"
