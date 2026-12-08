"""Unit tests for carbon.py. Run with: python -m pytest test_carbon.py"""
import numpy as np
import pytest

import aoi
import carbon
from grid import ARABLE, CANOPY, DENSE, GRASS, LOW, WET, load_real_grid
from scenarios import Levers, apply_levers


@pytest.fixture(scope="module")
def ks():
    return load_real_grid(aoi.HERE / "grid_kristianstad.parquet", aoi.preset("Kristianstad").geometry, 12)


def test_every_parameter_has_a_source_and_ordered_range():
    for k, v in carbon.load_params().items():
        assert v["source"].strip(), k
        lo, c, hi = sorted((v["low"], v["central"], v["high"]))
        assert lo <= c <= hi, k


def test_no_change_means_no_carbon_change(ks):
    r = carbon.evaluate(ks, ks.cls.copy())
    assert r.stock_change_tco2 == 0 and r.flux_change == 0


def test_drained_peat_under_arable_matches_ipcc():
    p = carbon.central()
    rate = carbon.ongoing_rate(np.array([ARABLE]), np.array([0.0]), np.array([1.0]), p, "AR5")[0]
    expected = ((7.9 + 0.31) * 44 / 12 + 58.25 / 1000 * 28 + 13 * 44 / 28 / 1000 * 265)
    assert rate == pytest.approx(expected, rel=1e-9)


def test_rewetting_arable_peat_cuts_emissions():
    p = carbon.central()
    o = np.array([1.0])
    drained = carbon.ongoing_rate(np.array([ARABLE]), np.array([0.0]), o, p)[0]
    rewetted = carbon.ongoing_rate(np.array([WET]), np.array([0.0]), o, p)[0]
    assert rewetted < drained


def test_wetland_on_mineral_soil_emits_methane():
    p = carbon.central()
    rate = carbon.ongoing_rate(np.array([WET]), np.array([0.0]), np.array([0.0]), p, "AR5")[0]
    assert rate == pytest.approx(235 / 1000 * 28)


def test_edge_growth_loses_carbon(ks):
    sc = apply_levers(ks, Levers(infill=0, restrict=0, canopy=0, wetland_ha=0))
    r = carbon.evaluate(ks, sc.cls)
    assert sc.n_edge > 0 and r.stock_change_tco2 < 0


def test_edge_growth_costs_more_than_infill_for_same_residents(ks):
    edge = carbon.evaluate(ks, apply_levers(ks, Levers(infill=0, restrict=0, canopy=0, wetland_ha=0)).cls)
    infill = carbon.evaluate(ks, apply_levers(ks, Levers(infill=100, canopy=0, wetland_ha=0)).cls)
    assert edge.stock_change_tco2 < infill.stock_change_tco2


def test_new_trees_not_credited_with_mature_stock(ks):
    sc = apply_levers(ks, Levers(infill=0, restrict=100, canopy=30, wetland_ha=0))
    r = carbon.evaluate(ks, sc.cls)
    assert sc.n_canopy > 0 and r.biomass_change_tco2 <= 0 and r.ongoing_change < 0


def test_pool_table_reproduces_cell_total(ks):
    ours = carbon.evaluate(ks, ks.cls).stock_base_tc
    tab = {r["lucode"]: r["c_above"] + r["c_below"] + r["c_dead"] + r["c_soil"] for r in carbon.pool_table(ks)}
    lookup = sum(tab[int(c)] for c in ks.cls[ks.mask])
    assert lookup == pytest.approx(ours, rel=1e-9)


def test_uncertainty_range_contains_central(ks):
    sc = apply_levers(ks, Levers())
    r = carbon.evaluate(ks, sc.cls)
    u = carbon.uncertainty(ks, sc.cls, n=200)
    assert u["stock"][0] <= r.stock_change_tco2 <= u["stock"][1]
