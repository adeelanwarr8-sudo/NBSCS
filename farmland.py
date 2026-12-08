"""Farmland module (design document, Section 8.2; plan step 6).

Counts the farmland a scenario takes, from the Jordbruksverket field blocks (2025) on the 100 m grid:

  - built on (edge growth): arable and pasture hectares, arable split by soil-quality level
    (High, Medium, Lower, from the SLU soil map of arable land via add_farm_quality.py);
  - quality-weighted loss = sum of hectares x weight (farmland_weights.csv);
  - greenfield land take = all non-built hectares converted to built-up;
  - restored to wetland: reported separately as reversible and not counted in the weighted loss.

Swedish context: under Miljöbalken 3 kap. 4 § "brukningsvärd jordbruksmark" (arable and pasture alike in
court practice) may be built on only to meet an essential public interest that cannot be met
satisfactorily elsewhere. The tool does not judge that test; it shows how much such land each scenario
uses so the alternatives can be compared.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from grid import ARABLE, DENSE, GRASS, LOW, WET, Grid

WEIGHTS_CSV = Path(__file__).with_name("farmland_weights.csv")
MB_NOTE = ("Miljöbalken 3 kap. 4 §: farmland fit for cultivation may be built on only for an essential public "
           "interest that cannot be met satisfactorily on other land")


def load_weights() -> dict:
    out = {}
    with open(WEIGHTS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k in ("low", "central", "high"):
                row[k] = float(row[k])
            out[row["key"]] = row
    return out


def central() -> dict:
    return {k: v["central"] for k, v in load_weights().items()}


@dataclass
class FarmResult:
    weighted_ha: float          # quality-weighted loss (arable by level + pasture), built on only
    weighted_low: float         # with every weight at its low value
    weighted_high: float        # with every weight at its high value
    arable_ha: float            # arable block land built on
    pasture_ha: float           # pasture block land built on
    by_level: dict | None       # {"High": ha, "Medium": ha, "Lower": ha, "No data": ha} of arable built on
    take_ha: float              # greenfield land take: non-built cells converted to built-up, ha
    wet_arable_ha: float        # arable land restored to wetland (reversible)
    wet_pasture_ha: float       # pasture land restored to wetland (reversible)
    basis: str                  # which data the result rests on


def evaluate(grid: Grid, scen_cls: np.ndarray, edge_mask: np.ndarray, w: dict | None = None) -> FarmResult:
    w = w or central()
    e = edge_mask
    wet_new = (scen_cls == WET) & (grid.cls != WET)
    built_new = np.isin(scen_cls, (DENSE, LOW)) & ~np.isin(grid.cls, (DENSE, LOW))
    take = float(built_new.sum()) * (grid.cell / 100.0) ** 2

    if grid.farm is not None:
        ar, pa = grid.farm_arable, grid.farm_pasture
        arable, pasture = float(ar[e].sum()), float(pa[e].sum())
        wa, wp = float(ar[wet_new].sum()), float(pa[wet_new].sum())
        if grid.fq_shares is not None:
            lv = {name: float((ar[e] * grid.fq_shares[k][e]).sum())
                  for k, name in ((1, "High"), (2, "Medium"), (3, "Lower"))}
            lv["No data"] = max(arable - sum(lv.values()), 0.0)

            def weighted():
                return (lv["High"] * w_["w_high"] + lv["Medium"] * w_["w_medium"] + lv["Lower"] * w_["w_lower"]
                        + lv["No data"] * w_["w_arable_nodata"] + pasture * w_["w_pasture"])
            basis = "Field blocks and SLU soil-based quality indicator"
        else:
            lv = None

            def weighted():
                return arable * w_["w_arable_unclassified"] + pasture * w_["w_pasture"]
            basis = "Field blocks; no quality layer for this area"
    else:
        # Synthetic grid: class-based farmland with quality classes 1-3.
        base = grid.cls[e]
        q = grid.quality[e] if grid.quality is not None else np.full(base.shape, 0)
        arable = float((base == ARABLE).sum())
        pasture = float((base == GRASS).sum())
        lv = {name: float(((base == ARABLE) & (q == k)).sum()) for k, name in ((1, "High"), (2, "Medium"), (3, "Lower"))}
        lv["No data"] = arable - sum(lv.values())
        wa = float(((grid.cls == ARABLE) & wet_new).sum())
        wp = float(((grid.cls == GRASS) & wet_new).sum())

        def weighted():
            return (lv["High"] * w_["w_high"] + lv["Medium"] * w_["w_medium"] + lv["Lower"] * w_["w_lower"]
                    + lv["No data"] * w_["w_arable_unclassified"] + pasture * w_["w_pasture"])
        basis = "Synthetic land cover and quality classes"

    rows = load_weights()
    vals = {}
    for which in ("low", "central", "high"):
        w_ = {k: (w[k] if which == "central" else rows[k][which]) for k in rows}
        vals[which] = float(weighted())
    return FarmResult(vals["central"], vals["low"], vals["high"], arable, pasture, lv, take, wa, wp, basis)


def notes(r: FarmResult) -> tuple[str, str]:
    """Card notes for the quality-weighted loss and the land take."""
    if r.by_level is not None:
        lv = r.by_level
        parts = [f"High {lv['High']:.0f}", f"Medium {lv['Medium']:.0f}", f"Lower {lv['Lower']:.0f}"]
        if lv.get("No data", 0) >= 0.5:
            parts.append(f"no soil data {lv['No data']:.0f}")
        arable = f"Arable land built on: {r.arable_ha:.0f} ha ({', '.join(parts)})"
    else:
        arable = f"Arable land built on: {r.arable_ha:.0f} ha (quality not available)"
    q = (f"{arable}; pasture {r.pasture_ha:.0f} ha. {r.basis}. {MB_NOTE}")
    t = (f"Restored to wetland, reversible and not counted here: {r.wet_arable_ha:.0f} ha arable, "
         f"{r.wet_pasture_ha:.0f} ha pasture")
    return q, t


def farmland_layer(grid: Grid, cls: np.ndarray) -> np.ndarray:
    """Quality class per cell (1-3; 0 = not farmland). Without quality data every farmland cell is class 2."""
    quality = grid.quality if grid.quality is not None else np.full(cls.shape, 2)
    if grid.real and grid.farm is not None:
        # Arable and pasture blocks still farmed in the scenario; blocks without soil data show as class 2.
        farmed = np.isin(farm_block_layer(grid, cls), (1, 2))
        return np.where(farmed, np.where(quality > 0, quality, 2), 0)
    return np.where(np.isin(cls, (ARABLE, GRASS)), quality, 0)


def farm_block_layer(grid: Grid, cls: np.ndarray) -> np.ndarray:
    """Field-block group per cell (FARM_BLOCKS); farmland built on or turned to wetland drops out."""
    lost = (cls != grid.cls) & np.isin(cls, (DENSE, LOW, WET))
    return np.where(lost, 0, grid.farm)
