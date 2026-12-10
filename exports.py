"""Exports (plan step 12): the scenario grid as a GeoPackage, a two-page PDF summary, and scenario
settings as JSON that can be loaded back."""

import json
import tempfile
from dataclasses import asdict
from datetime import date
from io import BytesIO
from pathlib import Path

import numpy as np

from grid import CLASSES, CLASS_ORDER, Grid
from scenarios import Levers

ENGINE = "v1.0 (carbon, transport and farmland exact; cooling and nutrients from InVEST surrogates)"


def settings_dict(study_name: str, area_km2: float, custom: bool, lv: Levers, acc) -> dict:
    return {"study_area": {"municipality": study_name, "area_km2": round(area_km2, 2),
                           "type": "custom" if custom else "preset"},
            "levers": asdict(lv), "accounting": asdict(acc), "exported": date.today().isoformat(), "engine": ENGINE}


def parse_settings(raw: bytes) -> tuple[dict, dict]:
    """Levers and accounting from an exported settings file; unknown keys are ignored."""
    d = json.loads(raw.decode("utf-8"))
    lv_keys = set(asdict(Levers()))
    levers = {k: (tuple(int(i) for i in v) if k == "corridor" else int(v))
              for k, v in d.get("levers", {}).items() if k in lv_keys}
    acc = {k: v for k, v in d.get("accounting", {}).items() if k in ("period_years", "gwp", "ev_share")}
    return levers, acc


def grid_cells(grid: Grid, sc, lv: Levers):
    """GeoDataFrame of the study-area cells with land cover before and after, and per-cell results."""
    import geopandas as gpd
    import shapely

    import surrogate
    rows, cols = np.nonzero(grid.mask)
    x = grid.x0 + cols * grid.cell
    y = grid.y0 - rows * grid.cell
    data = {"row": rows, "col": cols,
            "class_base": [CLASSES[int(c)][0] for c in grid.cls[rows, cols]],
            "class_scen": [CLASSES[int(c)][0] for c in sc.cls[rows, cols]],
            "changed": sc.changed[rows, cols]}
    if grid.frac is not None:
        for g, a in grid.frac.items():
            data[f"frac_{g}"] = np.round(a[rows, cols], 3)
    if grid.pop is not None:
        data["residents_2025"] = grid.pop["pop_total"][rows, cols]
        data["residents_after"] = surrogate.residents_after(grid, sc.cls)[rows, cols]
    b = surrogate.bundle(grid)
    if b is not None:
        maps = surrogate.predict(grid, sc.cls, lv.roofs, b)
        for t, name in (("t_air", "air_temp_c"), ("n_exp", "n_export_kg_ha"), ("p_exp", "p_export_kg_ha")):
            data[f"{name}_base"] = np.round(b.static[t][rows, cols], 4)
            data[f"{name}_scen"] = np.round(maps[t][rows, cols], 4)
    if grid.farm is not None:
        data["farm_arable_share"] = np.round(grid.farm_arable[rows, cols], 3)
    geom = shapely.box(x, y - grid.cell, x + grid.cell, y)
    return gpd.GeoDataFrame(data, geometry=geom, crs=3006)


def geopackage(grid: Grid, sc, lv: Levers) -> bytes:
    gdf = grid_cells(grid, sc, lv)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "scenario.gpkg"
        gdf.to_file(p, layer="cells", driver="GPKG")
        return p.read_bytes()


def summary_pdf(grid: Grid, sc, lv: Levers, kpis, settings: dict, study_name: str) -> bytes:
    """Two pages: lever settings and results; then baseline and scenario land-cover maps with a method note."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import ListedColormap

    from kpis import fmt
    buf = BytesIO()
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.95, "NBS-CarbonSim · scenario summary", fontsize=17, weight="bold")
        fig.text(0.07, 0.925, f"{study_name} · {settings['study_area']['area_km2']} km² · exported "
                 f"{settings['exported']} · engine {ENGINE}", fontsize=8, color="#555")
        lev = [("New residents to house by 2040", f"{lv.demand:,}"), ("Infill share", f"{lv.infill}%"),
               ("Edge-growth restriction", f"{lv.restrict}%"), ("Tree canopy increase", f"{lv.canopy}%"),
               ("Green roofs", f"{lv.roofs}% of eligible roofs"), ("Wetland restoration", f"{lv.wetland_ha} ha"),
               ("Electric car share 2040", f"{settings['accounting']['ev_share']}%"),
               ("Carbon accounting", f"{settings['accounting']['period_years']} years, GWP {settings['accounting']['gwp']}")]
        fig.text(0.07, 0.89, "Lever settings", fontsize=12, weight="bold")
        y = 0.865
        for a, b in lev:
            fig.text(0.09, y, a, fontsize=9)
            fig.text(0.55, y, b, fontsize=9)
            y -= 0.022
        y -= 0.015
        fig.text(0.07, y, "Results against the baseline (central, low to high)", fontsize=12, weight="bold")
        y -= 0.03
        for k in kpis:
            fig.text(0.09, y, k.title, fontsize=9, weight="bold")
            fig.text(0.55, y, f"{fmt(k.central, k.decimals)} {k.unit}", fontsize=9)
            y -= 0.018
            fig.text(0.11, y, f"{fmt(k.low, k.decimals)} to {fmt(k.high, k.decimals)} · {k.module}{'' if k.method == 'Exact' else ' · ' + k.method}"
                     + (f" · test {k.error}" if k.error else ""), fontsize=7.5, color="#555")
            y -= 0.026
        if sc.unmet_residents:
            fig.text(0.09, y, f"Residents not housed: {sc.unmet_residents:,}", fontsize=9, color="#A00")
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
        cmap = ListedColormap([CLASSES[c][1] for c in CLASS_ORDER])
        for ax, cls, title in ((axes[0], grid.cls, "Baseline"), (axes[1], sc.cls, "Scenario")):
            idx = np.vectorize(lambda c: CLASS_ORDER.index(c) if c in CLASS_ORDER else -1)(cls).astype(float)
            idx[~grid.mask] = np.nan
            ax.imshow(idx, cmap=cmap, vmin=-0.5, vmax=len(CLASS_ORDER) - 0.5, interpolation="nearest")
            if title == "Scenario":
                rr, cc = np.nonzero(sc.changed)
                ax.scatter(cc, rr, s=1.2, c="#16211C", marker="s", linewidths=0)
            ax.set_title(title, fontsize=12)
            ax.set_axis_off()
        handles = [plt.Rectangle((0, 0), 1, 1, color=CLASSES[c][1]) for c in CLASS_ORDER]
        fig.legend(handles, [CLASSES[c][0] for c in CLASS_ORDER], loc="lower center", ncol=5, fontsize=8, frameon=False)
        fig.text(0.05, 0.04, "Method: 100 m cells from NMD2023 land cover and Swedish open data. Carbon, transport and "
                 "farmland are computed from cited parameters; cooling and nutrients from fast estimates "
                 "trained on runs of detailed models. Dark squares mark changed cells. Data sources: the app's Data sources tab.",
                 fontsize=7, color="#444", wrap=True)
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()
