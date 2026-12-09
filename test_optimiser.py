"""Tests for the NSGA-II optimiser (run: python -m pytest test_optimiser.py)."""

import geopandas as gpd
import shapely

import aoi
import optimiser
from grid import load_real_grid
from kpis import Accounting
from scenarios import Levers

W = {"carbon": 40, "heat": 35, "nutrient": 15, "farmland": 10}


def _grid():
    geom = shapely.union_all(gpd.read_file(aoi.HERE / "aoi_kristianstad_core.geojson").to_crs(3006).geometry.values)
    return load_real_grid(aoi.HERE / "grid_kristianstad.parquet", geom, 12)


def test_front_respects_budget_cost_and_housing():
    g = _grid()
    df = optimiser.search(g, Levers(), Accounting(), 120, W, cost_ceiling_msek=150, pop_size=12, generations=2)
    assert len(df) and df["pareto"].any()
    assert (df["land_ha"] <= 120).all() and (df["cost_msek"] <= 150).all() and (df["unmet"] == 0).all()


def test_costs_have_sources():
    for k, v in optimiser.load_costs().items():
        assert v["source"].strip() and v["low"] <= v["central"] <= v["high"], k
