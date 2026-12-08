"""Tests for transport.py and fit_vkt.py (run: python -m pytest test_transport.py)."""

import geopandas as gpd
import numpy as np
import pytest
import shapely

import aoi
import transport
from grid import build_kristianstad, load_real_grid
from scenarios import Levers, apply_levers


def _grid(name, area):
    geom = shapely.union_all(gpd.read_file(aoi.HERE / area).to_crs(3006).geometry.values)
    return load_real_grid(aoi.HERE / f"grid_{name}.parquet", geom, 12)


@pytest.fixture(scope="module")
def grids():
    return {n: _grid(n, f"aoi_{n}_municipality.geojson") for n in ("stockholm", "kristianstad")}


def test_fitted_intercept_reproduces_municipal_mean(grids):
    p = transport.central()
    for name, g in grids.items():
        pop = transport.residents(g) * g.mask
        x = transport.shape(transport.density(pop, p), *transport.distances_km(g), p)
        mean = np.exp(p[f"a_{name}"]) * (pop * x).sum() / pop.sum()
        assert mean == pytest.approx(p[f"residents_per_car_km_{name}"], rel=0.005)


def test_more_driving_farther_out_and_at_lower_density():
    p = transport.central()
    one = np.ones(3)
    assert np.all(np.diff(transport.shape(one * 2000, np.array([1, 3, 8]), one, p)) > 0)
    assert np.all(np.diff(transport.shape(np.array([8000, 2000, 300]), one * 2, one, p)) > 0)


def test_no_infill_avoids_nothing(grids):
    g = grids["kristianstad"]
    sc = apply_levers(g, Levers(infill=0))
    assert transport.evaluate(g, sc.cls, 60).avoided_t == 0.0


def test_infill_avoids_emissions_and_scales_with_ev_share(grids):
    g = grids["kristianstad"]
    sc = apply_levers(g, Levers(infill=100))
    r0, r60, r100 = (transport.evaluate(g, sc.cls, ev) for ev in (0, 60, 100))
    assert r0.vkt_infill < r0.vkt_edge
    assert r0.avoided_t > r60.avoided_t > r100.avoided_t > 0
    ratio = r60.avoided_t / r0.avoided_t
    p = transport.central()
    assert ratio == pytest.approx((0.4 * p["ef_ice"] + 0.6 * p["ef_ev"]) / p["ef_ice"], rel=1e-9)


def test_range_brackets_central(grids):
    g = grids["stockholm"]
    sc = apply_levers(g, Levers())
    c = transport.evaluate(g, sc.cls, 60).avoided_t
    lo, hi = transport.uncertainty(g, sc.cls, 60, n=100)
    assert lo <= c <= hi


def test_synthetic_grid_runs():
    g = build_kristianstad()
    sc = apply_levers(g, Levers())
    assert transport.evaluate(g, sc.cls, 60).avoided_t > 0
