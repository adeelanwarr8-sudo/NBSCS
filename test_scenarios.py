"""Tests for the scenario generator (run: python -m pytest test_scenarios.py)."""

import geopandas as gpd
import numpy as np
import pytest
import shapely

import aoi
from grid import CANOPY, WATER, WET, build_kristianstad, load_real_grid
from scenarios import Levers, apply_levers


@pytest.fixture(scope="module")
def kgrid():
    geom = shapely.union_all(gpd.read_file(aoi.HERE / "aoi_kristianstad_core.geojson").to_crs(3006).geometry.values)
    return load_real_grid(aoi.HERE / "grid_kristianstad.parquet", geom, 12)


def test_baseline_changes_nothing(kgrid):
    sc = apply_levers(kgrid, Levers(demand=0, canopy=0, roofs=0, wetland_ha=0))
    assert not sc.changed.any()


def test_housing_demand_is_met_or_reported(kgrid):
    for infill, restrict in ((100, 0), (0, 0), (0, 100)):
        sc = apply_levers(kgrid, Levers(demand=6000, infill=infill, restrict=restrict))
        housed = (sc.n_infill + sc.n_edge) * 120
        assert housed + sc.unmet_residents >= 6000 - 120


def test_more_wetland_converts_more_cells(kgrid):
    a = apply_levers(kgrid, Levers(wetland_ha=20)).n_wetland
    b = apply_levers(kgrid, Levers(wetland_ha=100)).n_wetland
    assert a == 20 and b == 100


def test_drawn_corridor_becomes_canopy_but_skips_water(kgrid):
    flat = kgrid.cls.ravel()
    land = np.flatnonzero(kgrid.mask.ravel() & ~np.isin(flat, (WATER, WET, CANOPY)))[:30]
    water = np.flatnonzero(kgrid.mask.ravel() & (flat == WATER))[:10]
    lv = Levers(demand=0, canopy=0, roofs=0, wetland_ha=0, corridor=tuple(int(i) for i in np.r_[land, water]))
    sc = apply_levers(kgrid, lv)
    assert (sc.cls.ravel()[land] == CANOPY).all()
    assert (sc.cls.ravel()[water] == WATER).all()


def test_synthetic_grid_runs():
    sc = apply_levers(build_kristianstad(), Levers())
    assert sc.changed.any()
