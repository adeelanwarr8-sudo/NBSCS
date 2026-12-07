"""Study areas: the two presets and the rules for custom areas.

Presets
- Stockholm: the whole municipality (Kommungränser Sverige boundary).
- Kristianstad: the core area = SCB urban area + 2 km buffer, united with the
  Helge å Ramsar site, clipped to the municipality (see make_kristianstad_core.py).

Custom areas must lie inside Stockholm or Kristianstad municipality.
Parts outside are clipped off; areas entirely outside are refused.
"""

import io
import os
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

HERE = Path(__file__).parent
CRS_METRIC = 3006  # SWEREF 99 TM
CELL_KM2 = 0.01    # one 100 m cell

MUNICIPALITY_FILES = {
    "Stockholm": "aoi_stockholm_municipality.geojson",
    "Kristianstad": "aoi_kristianstad_municipality.geojson",
}
PRESET_FILES = {
    "Stockholm": "aoi_stockholm_municipality.geojson",
    "Kristianstad": "aoi_kristianstad_core.geojson",
}

# Both municipal boundaries are detailed (Kommungränser Sverige), so no edge tolerance is needed.
EDGE_TOLERANCE_M = 0
MIN_KM2 = 1.0
MAX_KM2 = {"demo": 50.0, "server": 250.0}
MAX_SIDE_KM = 25.0


def deployment() -> str:
    """'demo' (public, default) or 'server' (project server); set with the NBS_DEPLOYMENT variable."""
    return "server" if os.environ.get("NBS_DEPLOYMENT", "").lower() == "server" else "demo"


@dataclass
class AoiResult:
    ok: bool
    municipality: str | None = None
    geometry: object = None           # shapely geometry in EPSG:3006
    area_km2: float = 0.0
    removed_km2: float = 0.0
    messages: list = field(default_factory=list)  # (level, text), level in info / warning / error

    @property
    def cells(self) -> int:
        return int(round(self.area_km2 / CELL_KM2))

    def to_wgs84(self) -> gpd.GeoDataFrame:
        return gpd.GeoDataFrame({"municipality": [self.municipality]}, geometry=[self.geometry],
                                crs=CRS_METRIC).to_crs(4326)


def _read(name: str) -> gpd.GeoDataFrame:
    return gpd.read_file(HERE / name).to_crs(CRS_METRIC)


def municipality(name: str):
    return unary_union(_read(MUNICIPALITY_FILES[name]).geometry)


def preset(name: str) -> AoiResult:
    geom = unary_union(_read(PRESET_FILES[name]).geometry)
    return AoiResult(ok=True, municipality=name, geometry=geom, area_km2=geom.area / 1e6)


def read_upload(filename: str, data: bytes) -> gpd.GeoDataFrame:
    """Read an uploaded GeoJSON, GeoPackage or zipped shapefile."""
    suffix = Path(filename).suffix.lower()
    if suffix in (".geojson", ".json", ".gpkg"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"upload{suffix}"
            path.write_bytes(data)
            return gpd.read_file(path)
    if suffix == ".zip":
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(io.BytesIO(data)) as zf:
            for member in zf.namelist():
                target = (Path(tmp) / member).resolve()
                if not str(target).startswith(str(Path(tmp).resolve())):
                    raise ValueError("The zip file contains an unsafe path.")
            zf.extractall(tmp)
            shps = list(Path(tmp).rglob("*.shp"))
            if not shps:
                raise ValueError("No .shp file found in the zip.")
            return gpd.read_file(shps[0])
    raise ValueError("Upload a GeoJSON, GeoPackage or zipped shapefile.")


def _polygons_only(geom):
    geom = make_valid(geom)
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    parts = [g for g in getattr(geom, "geoms", []) if isinstance(g, (Polygon, MultiPolygon))]
    return unary_union(parts) if parts else None


def validate_custom(gdf: gpd.GeoDataFrame, mode: str | None = None) -> AoiResult:
    mode = mode or deployment()
    msgs = []
    if gdf is None or gdf.empty:
        return AoiResult(ok=False, messages=[("error", "The file contains no shapes.")])
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
        msgs.append(("warning", "The file has no coordinate system; it was read as WGS 84 (longitude, latitude)."))
    geom = _polygons_only(unary_union(gdf.to_crs(CRS_METRIC).geometry))
    if geom is None or geom.is_empty:
        return AoiResult(ok=False, messages=msgs + [("error", "The file contains no polygon. Draw or upload an area, not a point or line.")])

    # Find the municipality it overlaps most, and clip the area to it.
    best, best_area, clipped = None, 0.0, None
    for name in MUNICIPALITY_FILES:
        part = geom.intersection((municipality(name).buffer(EDGE_TOLERANCE_M) if EDGE_TOLERANCE_M else municipality(name)))
        if part.area > best_area:
            best, best_area, clipped = name, part.area, part
    if best is None:
        return AoiResult(ok=False, messages=msgs + [(
            "error", "Custom areas must lie within Stockholm or Kristianstad municipality. This area is outside both.")])

    clipped = _polygons_only(clipped)
    removed = (geom.area - clipped.area) / 1e6
    if removed > 0.01:
        msgs.append(("warning", f"{removed:,.1f} km² outside {best} municipality was removed."))
    area = clipped.area / 1e6
    limit = MAX_KM2[mode]
    minx, miny, maxx, maxy = clipped.bounds
    side = max(maxx - minx, maxy - miny) / 1000
    result = AoiResult(ok=True, municipality=best, geometry=clipped, area_km2=area, removed_km2=max(removed, 0))
    if area < MIN_KM2:
        result.ok = False
        msgs.append(("error", f"The area is {area:,.2f} km²; the minimum is {MIN_KM2:g} km²."))
    elif area > limit:
        result.ok = False
        where = "on the public demo" if mode == "demo" else "on this server"
        msgs.append(("error", f"The area is {area:,.0f} km²; the limit {where} is {limit:g} km². Draw a smaller area."))
    elif side > MAX_SIDE_KM:
        result.ok = False
        msgs.append(("error", f"The area is {side:,.0f} km across; the limit is {MAX_SIDE_KM:g} km on its longest side."))
    else:
        msgs.append(("info", f"Accepted: {area:,.1f} km² in {best} municipality, about {result.cells:,} grid cells."))
    result.messages = msgs
    return result
