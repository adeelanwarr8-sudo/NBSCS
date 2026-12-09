"""How a scenario changes land cover inside a 100 m cell (shared by the app and the pipeline).

A cell that a scenario turns into another class takes that class's typical make-up in the same study
area: the mean share of each NMD land-cover code over the baseline cells of that class ("templates",
computed by run_training_set.py and stored in surrogate_templates_<place>.json). Green roofs turn the
chosen share of building pixels in dense and industrial cells into a green-roof code (59, not an NMD code).

The pipeline writes these changes into the 10 m NMD raster before running InVEST (burn); the app applies
the same shares to the 100 m pixel-group fractions that the surrogate models read (scenario_shares).
Both sides use the same templates, so the surrogate sees in the app exactly what InVEST saw in training.
"""

import json
from pathlib import Path

import numpy as np

from grid import CANOPY, DENSE, IND, LOW, PIXEL_GROUPS, WET, Grid

HERE = Path(__file__).parent
GREEN_ROOF_CODE = 59
GROUPS = PIXEL_GROUPS + ["green_roof"]
TARGET_CLASSES = (DENSE, LOW, CANOPY, WET)  # classes a scenario can create

# NMD code -> pixel group (as build_grid.py NMD_TO_PIXEL), plus green roofs.
CODE_GROUP = {51: "building", 52: "paved", 53: "paved", 54: "bare", 411: "bare", 412: "bare", 413: "bare",
              3: "arable", 61: "water", 62: "water", GREEN_ROOF_CODE: "green_roof"}
CODE_GROUP.update({c: "forest" for c in (111, 112, 113, 114, 115, 116, 117, 118,
                                         121, 122, 123, 124, 125, 126, 127, 128, 23, 43)})
CODE_GROUP.update({c: "wetland" for c in (200, 211, 212, 213, 214, 215, 216, 217, 218,
                                          221, 222, 223, 224, 225, 226, 227, 228)})
CODE_GROUP.update({c: "open_veg" for c in (4211, 4212, 4213, 4221, 4222, 4223, 4231, 4232, 4233)})


def templates_path(place: str) -> Path:
    return HERE / f"surrogate_templates_{place}.json"


def load_templates(place: str) -> dict | None:
    p = templates_path(place)
    if not p.exists():
        return None
    t = json.loads(p.read_text())
    return {int(k): v for k, v in t.items()}


def scenario_shares(grid: Grid, scen_cls: np.ndarray, roofs: float, templates: dict) -> tuple[dict, np.ndarray]:
    """Pixel-group shares (0-1) and canopy cover (%) per cell for a scenario."""
    shares = {g: grid.frac.get(g, np.zeros(grid.cls.shape)).copy() for g in PIXEL_GROUPS}
    shares["green_roof"] = np.zeros(grid.cls.shape)
    canopy = np.nan_to_num(grid.canopy.copy() if grid.canopy is not None else np.zeros(grid.cls.shape))
    changed = scen_cls != grid.cls
    for c in TARGET_CLASSES:
        m = changed & (scen_cls == c)
        if not m.any() or c not in templates:
            continue
        for g in GROUPS:
            shares[g][m] = templates[c]["groups"].get(g, 0.0)
        canopy[m] = templates[c]["canopy_pct"]
    if roofs > 0:
        m = np.isin(scen_cls, (DENSE, IND))
        moved = shares["building"] * (roofs / 100.0) * m
        shares["building"] = shares["building"] - moved
        shares["green_roof"] = shares["green_roof"] + moved
    return shares, canopy


def burn(lulc: np.ndarray, x0: float, y0: float, px: float, grid: Grid, scen_cls: np.ndarray, roofs: float,
         templates: dict, nodata: int = 65535, seed: int = 0) -> np.ndarray:
    """Write a scenario into a 10 m land-cover array whose left/top edge is (x0, y0). Changed cells get
    their target class's code make-up (exact pixel counts, random positions); green roofs replace the
    chosen share of building pixels in dense and industrial cells."""
    out = lulc.copy()
    rng = np.random.default_rng(seed)
    k = int(round(grid.cell / px))
    col0 = int(round((grid.x0 - x0) / px))
    row0 = int(round((y0 - grid.y0) / px))
    changed = scen_cls != grid.cls
    for c in TARGET_CLASSES:
        if c not in templates:
            continue
        codes = np.array([int(x) for x in templates[c]["codes"]])
        w = np.array(list(templates[c]["codes"].values()), dtype=float)
        for r, q in zip(*np.nonzero(changed & (scen_cls == c))):
            rs, cs = row0 + r * k, col0 + q * k
            if rs < 0 or cs < 0 or rs + k > out.shape[0] or cs + k > out.shape[1]:
                continue
            blk = out[rs:rs + k, cs:cs + k]
            valid = blk != nodata
            n = int(valid.sum())
            if n == 0:
                continue
            counts = np.floor(w / w.sum() * n).astype(int)
            counts[np.argsort(-(w / w.sum() * n - counts))[: n - counts.sum()]] += 1
            vals = rng.permutation(np.repeat(codes, counts))
            blk[valid] = vals
    if roofs > 0:
        for r, q in zip(*np.nonzero(np.isin(scen_cls, (DENSE, IND)))):
            rs, cs = row0 + r * k, col0 + q * k
            if rs < 0 or cs < 0 or rs + k > out.shape[0] or cs + k > out.shape[1]:
                continue
            blk = out[rs:rs + k, cs:cs + k]
            idx = np.flatnonzero(blk == 51)
            n = int(round(idx.size * roofs / 100.0))
            if n:
                sel = rng.choice(idx, n, replace=False)
                blk.ravel()[sel] = GREEN_ROOF_CODE
    return out


def make_templates(grid: Grid, lulc: np.ndarray, x0: float, y0: float, px: float, nodata: int = 65535) -> dict:
    """Mean code make-up, pixel-group shares and canopy cover of the baseline cells of each target class."""
    k = int(round(grid.cell / px))
    col0 = int(round((grid.x0 - x0) / px))
    row0 = int(round((y0 - grid.y0) / px))
    out = {}
    for c in TARGET_CLASSES:
        rows, cols = np.nonzero((grid.cls == c) & grid.mask)
        counts: dict = {}
        total = 0
        for r, q in zip(rows, cols):
            rs, cs = row0 + r * k, col0 + q * k
            if rs < 0 or cs < 0 or rs + k > lulc.shape[0] or cs + k > lulc.shape[1]:
                continue
            u, n = np.unique(lulc[rs:rs + k, cs:cs + k], return_counts=True)
            for a, b in zip(u, n):
                if a != nodata:
                    counts[int(a)] = counts.get(int(a), 0) + int(b)
                    total += int(b)
        if total == 0:
            continue
        codes = {str(a): b / total for a, b in sorted(counts.items(), key=lambda kv: -kv[1]) if b / total >= 0.005}
        norm = sum(codes.values())
        codes = {a: v / norm for a, v in codes.items()}
        groups = {g: 0.0 for g in GROUPS}
        for a, v in codes.items():
            groups[CODE_GROUP.get(int(a), "bare")] += v
        can = grid.canopy[(grid.cls == c) & grid.mask] if grid.canopy is not None else np.array([0.0])
        out[c] = {"cells": int(rows.size), "codes": codes, "groups": groups,
                  "canopy_pct": float(np.nanmean(can)) if can.size else 0.0}
    return out
