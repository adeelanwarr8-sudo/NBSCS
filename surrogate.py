"""Surrogates of InVEST Urban Cooling and NDR (design document, Section 9; plan step 9).

For each study area, gradient-boosting models trained by train_surrogates.py on the InVEST training set
(run_training_set.py) predict, for every 100 m cell, how a scenario changes:
  t_air  hot-day air temperature (°C), Urban Cooling
  n_exp  nitrogen export to streams (kg/ha/yr), NDR
  p_exp  phosphorus export to streams (kg/ha/yr), NDR
The inputs are the cell's land-cover make-up before and after the scenario, the change averaged over
about 500 m, 1 km and 2 km around it, and the cell's baseline InVEST values. Cells with no change within
about 750 m keep their baseline values exactly.

Files per study area: surrogate_<place>.npz (baseline InVEST values on the training grid) and
surrogate_<place>_<target>.joblib; test scores in surrogate_metrics.json.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

import scenario_lulc
from grid import Grid

HERE = Path(__file__).parent
TARGETS = ("t_air", "n_exp", "p_exp")
WINDOWS = (5, 11, 21)          # cells: about 500 m, 1.1 km and 2.1 km squares
AFFECT_WINDOW = 15             # cells further than this (about 750 m) from any change keep their baseline value
METRICS = HERE / "surrogate_metrics.json"


def channels(shares: dict, canopy: np.ndarray) -> np.ndarray:
    """(n_channels, rows, cols): pixel-group shares and canopy cover (0-1)."""
    return np.stack([shares[g] for g in scenario_lulc.GROUPS] + [np.nan_to_num(canopy) / 100.0])


def _window_mean(a: np.ndarray, mask: np.ndarray, w: int) -> np.ndarray:
    num = uniform_filter(np.where(mask, a, 0.0), size=w, mode="constant")
    den = uniform_filter(mask.astype(float), size=w, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, 0.0)


def features(base_ch: np.ndarray, scen_ch: np.ndarray, static: dict, mask: np.ndarray):
    """Feature matrix for the cells near a change, and a boolean map of those cells."""
    delta = scen_ch - base_ch
    changed = np.abs(delta).sum(axis=0) > 1e-9
    affected = mask & (uniform_filter(changed.astype(float), size=AFFECT_WINDOW, mode="constant") > 0)
    cols = [scen_ch[i][affected] for i in range(scen_ch.shape[0])]
    cols += [delta[i][affected] for i in range(delta.shape[0])]
    for w in WINDOWS:
        cols += [_window_mean(delta[i], mask, w)[affected] for i in range(delta.shape[0])]
    cols += [np.nan_to_num(static[k])[affected] for k in ("t_air", "n_exp", "p_exp", "hm")]
    return np.column_stack(cols) if cols and affected.any() else np.zeros((0, len(cols))), affected


@dataclass
class Bundle:
    static: dict          # baseline InVEST values on this grid
    models: dict          # target -> fitted model
    templates: dict
    covered: np.ndarray   # cells inside the training grid


@lru_cache(maxsize=4)
def _load(place: str):
    import joblib
    npz = HERE / f"surrogate_{place}.npz"
    if not npz.exists():
        return None
    z = np.load(npz)
    models = {}
    for t in TARGETS:
        p = HERE / f"surrogate_{place}_{t}.joblib"
        if p.exists():
            models[t] = joblib.load(p)
    templates = scenario_lulc.load_templates(place)
    if not models or templates is None:
        return None
    return z, models, templates


def bundle(grid: Grid) -> Bundle | None:
    """Surrogates for this grid, with baseline values cut to it; None if not available."""
    if not grid.real or grid.frac is None:
        return None
    got = _load(grid.place)
    if got is None:
        return None
    z, models, templates = got
    off_r = int(round((float(z["y0"]) - grid.y0) / grid.cell))
    off_c = int(round((grid.x0 - float(z["x0"])) / grid.cell))
    nr, nc = grid.cls.shape
    static = {}
    covered = np.zeros((nr, nc), dtype=bool)
    for k in ("t_air", "n_exp", "p_exp", "hm"):
        src = z[k]
        out = np.full((nr, nc), np.nan, dtype=float)
        r0, c0 = max(0, off_r), max(0, off_c)
        r1, c1 = min(nr, src.shape[0] + off_r), min(nc, src.shape[1] + off_c)
        if r1 > r0 and c1 > c0:
            out[r0:r1, c0:c1] = src[r0 - off_r:r1 - off_r, c0 - off_c:c1 - off_c]
        static[k] = out
    covered = np.isfinite(static["t_air"]) & grid.mask
    return Bundle(static, models, templates, covered)


def predict(grid: Grid, scen_cls: np.ndarray, roofs: float, b: Bundle, targets=TARGETS) -> dict:
    """Scenario maps for each target (baseline + predicted change), on the grid."""
    base_sh, base_can = scenario_lulc.scenario_shares(grid, grid.cls, 0, b.templates)
    scen_sh, scen_can = scenario_lulc.scenario_shares(grid, scen_cls, roofs, b.templates)
    X, affected = features(channels(base_sh, base_can), channels(scen_sh, scen_can), b.static, b.covered)
    from threadpoolctl import threadpool_limits
    out = {}
    with threadpool_limits(1):  # one thread is ten times faster here than OpenMP on small batches
        for t in targets:
            v = b.static[t].copy()
            if t in b.models and X.shape[0]:
                v[affected] = v[affected] + b.models[t]["model"].predict(X)
            out[t] = v
    return out


def residents_after(grid: Grid, scen_cls: np.ndarray) -> np.ndarray:
    """Residents per cell after the scenario: today's (SCB 2025) plus 120 per infill or edge-growth cell."""
    from grid import DENSE, LOW
    from scenarios import RESIDENTS_PER_CELL
    total = grid.pop["pop_total"].copy() if grid.pop is not None else np.zeros(grid.cls.shape)
    new = ((grid.cls == LOW) & (scen_cls == DENSE)) | ((scen_cls == LOW) & (grid.cls != LOW))
    return total + new * RESIDENTS_PER_CELL


def resident_mean(values: np.ndarray, weights: np.ndarray, covered: np.ndarray) -> float:
    """Resident-weighted mean over the covered cells (plain mean if nobody lives there)."""
    w = np.where(covered & np.isfinite(values), weights, 0.0)
    if w.sum() <= 0:
        ok = covered & np.isfinite(values)
        return float(values[ok].mean()) if ok.any() else 0.0
    return float((np.nan_to_num(values) * w).sum() / w.sum())


def metrics(place: str) -> dict | None:
    if not METRICS.exists():
        return None
    return json.loads(METRICS.read_text()).get(place)
