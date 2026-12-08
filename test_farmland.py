"""Tests for farmland.py (run: python -m pytest test_farmland.py)."""

import geopandas as gpd
import pytest
import shapely

import aoi
import farmland
from grid import build_kristianstad, load_real_grid
from scenarios import Levers, apply_levers


@pytest.fixture(scope="module")
def kgrid():
    geom = shapely.union_all(gpd.read_file(aoi.HERE / "aoi_kristianstad_core.geojson").to_crs(3006).geometry.values)
    return load_real_grid(aoi.HERE / "grid_kristianstad.parquet", geom, 12)


def test_levels_add_up_to_arable(kgrid):
    sc = apply_levers(kgrid, Levers(infill=0, restrict=0))
    r = farmland.evaluate(kgrid, sc.cls, sc.edge_mask)
    assert sum(r.by_level.values()) == pytest.approx(r.arable_ha, abs=1e-6)
    assert r.weighted_low <= r.weighted_ha <= r.weighted_high
    assert r.weighted_ha <= r.arable_ha + r.pasture_ha


def test_more_edge_growth_loses_more(kgrid):
    a = farmland.evaluate(kgrid, *(lambda s: (s.cls, s.edge_mask))(apply_levers(kgrid, Levers(infill=100))))
    b = farmland.evaluate(kgrid, *(lambda s: (s.cls, s.edge_mask))(apply_levers(kgrid, Levers(infill=0, restrict=0))))
    assert a.weighted_ha == 0 and a.take_ha == 0
    assert b.weighted_ha > 0 and b.take_ha >= b.arable_ha


def test_wetland_is_reported_not_counted(kgrid):
    no_wet = apply_levers(kgrid, Levers(wetland_ha=0))
    wet = apply_levers(kgrid, Levers(wetland_ha=60))
    r0 = farmland.evaluate(kgrid, no_wet.cls, no_wet.edge_mask)
    r1 = farmland.evaluate(kgrid, wet.cls, wet.edge_mask)
    assert r1.wet_arable_ha + r1.wet_pasture_ha > 0
    assert r1.weighted_ha == pytest.approx(r0.weighted_ha)


def test_weights_have_sources():
    for k, v in farmland.load_weights().items():
        assert v["source"].strip(), k
        assert v["low"] <= v["central"] <= v["high"], k


def test_synthetic_grid_runs():
    g = build_kristianstad()
    sc = apply_levers(g, Levers())
    r = farmland.evaluate(g, sc.cls, sc.edge_mask)
    assert r.take_ha == sc.n_edge and r.weighted_ha > 0
