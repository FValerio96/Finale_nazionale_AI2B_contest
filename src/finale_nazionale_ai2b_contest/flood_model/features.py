"""Caratteristiche del modello di suscettibilità (M1, M3).

Nessuna caratteristica usa i prodotti Copernicus: le etichette vengono solo da `sampling.py`.
"""
import math
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError

import geopandas as gpd
import numpy as np
import osmium
import pandas as pd
import rasterio
import shapely

from ..sources import download_missing, source_file

DEM_URL = "https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"
WATERWAYS = ("river", "canal", "stream")
METRIC_CRS = "EPSG:32632"
FEATURES = (
    "elevation_m",
    "slope_deg",
    "dist_waterway_m",
    "rel_height_m",
    "idrogeo_p3_pct",
    "idrogeo_p2_pct",
    "idrogeo_p1_pct",
    "soil_consumed_2022_pct",
)
# Colonne che non devono mai comparire fra le caratteristiche (controllo contro la fuga dell'etichetta).
FORBIDDEN = ("label", "flooded", "trace", "snapshot", "feature_id", "ems")


def dem_tile_names(bounds) -> list[str]:
    minx, miny, maxx, maxy = bounds
    names = []
    for lat in range(math.floor(miny), math.floor(maxy) + 1):
        for lon in range(math.floor(minx), math.floor(maxx) + 1):
            ns = "N" if lat >= 0 else "S"
            ew = "E" if lon >= 0 else "W"
            names.append(f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM")
    return names


def ensure_dem(raw_dir: Path, bounds, *, download: bool, data_dir: Path) -> tuple[list[Path], list[dict]]:
    """Scarica (se richiesto) le tile Copernicus GLO-30 che coprono `bounds`."""
    target_dir = raw_dir / "dem"
    paths, records = [], []
    for name in dem_tile_names(bounds):
        target = target_dir / f"{name}.tif"
        url = DEM_URL.format(name=name)
        if download and not target.is_file():
            try:
                download_missing(url, target)
            except HTTPError as error:
                records.append({"tile": name, "url": url, "status": f"http_{error.code}"})
                continue
        if target.is_file():
            paths.append(target)
            records.append({"tile": name, "url": url, "status": "available", **source_file(target, data_dir)})
        else:
            records.append({"tile": name, "url": url, "status": "missing"})
    if not paths:
        raise FileNotFoundError(f"Nessuna tile DEM in {target_dir}. Esegui il comando con --download.")
    return paths, records


def sample_dem(tiles: list[Path], lons: np.ndarray, lats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quota (m) e pendenza (gradi, metodo di Horn sul 3x3) nei punti, tile per tile."""
    elevation = np.full(len(lons), np.nan)
    slope = np.full(len(lons), np.nan)
    for path in tiles:
        with rasterio.open(path) as source:
            left, bottom, right, top = source.bounds
            inside = (lons >= left) & (lons < right) & (lats > bottom) & (lats <= top) & np.isnan(elevation)
            if not inside.any():
                continue
            band = source.read(1).astype(np.float64)
            if source.nodata is not None:
                band[band == source.nodata] = np.nan
            rows, cols = rasterio.transform.rowcol(source.transform, lons[inside], lats[inside])
            rows = np.clip(np.asarray(rows), 1, band.shape[0] - 2)
            cols = np.clip(np.asarray(cols), 1, band.shape[1] - 2)
            res_x_deg, res_y_deg = source.res
        z = {(dr, dc): band[rows + dr, cols + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1)}
        lat_rad = np.radians(lats[inside])
        dx = res_x_deg * 111_320.0 * np.cos(lat_rad)
        dy = res_y_deg * 110_574.0
        dzdx = ((z[-1, 1] + 2 * z[0, 1] + z[1, 1]) - (z[-1, -1] + 2 * z[0, -1] + z[1, -1])) / (8 * dx)
        dzdy = ((z[1, -1] + 2 * z[1, 0] + z[1, 1]) - (z[-1, -1] + 2 * z[-1, 0] + z[-1, 1])) / (8 * dy)
        elevation[inside] = z[0, 0]
        slope[inside] = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    return elevation, slope


def read_waterways(pbf: Path, cache: Path) -> gpd.GeoDataFrame:
    """Corsi d'acqua `waterway=river|canal|stream` dallo stesso estratto OSM regionale."""
    if cache.is_file():
        return gpd.read_file(cache, layer="waterways")
    tag_filter = osmium.filter.TagFilter(*(("waterway", kind) for kind in WATERWAYS))
    reader = (
        osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY)
        .with_locations()
        .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
        .with_filter(tag_filter)
    )
    factory = osmium.geom.WKBFactory()
    rows = []
    for way in reader:
        try:
            line = shapely.from_wkb(factory.create_linestring(way))
        except (osmium.InvalidLocationError, RuntimeError):
            continue
        rows.append({"osm_id": f"way/{way.id}", "waterway": way.tags.get("waterway"), "geometry": line})
    frame = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_file(cache, layer="waterways", driver="GPKG")
    return frame


def read_soil_consumption(path: Path) -> pd.DataFrame:
    """Suolo consumato a fine 2022 (prima dell'evento) per comune, ricostruito dal 2025 e dagli incrementi netti."""
    table = pd.read_excel(path, sheet_name="Comuni_2006_2025", dtype=str)

    def numeric(column: str) -> pd.Series:
        values = table[column].str.strip().str.replace(",", ".", regex=False)
        return pd.to_numeric(values, errors="coerce")

    hectares_2025 = numeric("Suolo consumato 2025 [ettari]")
    share_2025 = numeric("Suolo consumato 2025 [%]")
    net_since_2022 = sum(numeric(f"Incremento netto {period} [ettari]") for period in ("2022-2023", "2023-2024", "2024-2025"))
    area_hectares = hectares_2025 / (share_2025 / 100)
    hectares_2022 = hectares_2025 - net_since_2022
    frame = pd.DataFrame({
        "municipality_id": table["PRO_COM"].str.strip().str.replace(r"\.0+$", "", regex=True).str.zfill(6),
        "soil_consumed_2022_pct": 100 * hectares_2022 / area_hectares,
    })
    return frame.dropna().drop_duplicates("municipality_id")


@dataclass
class FeatureContext:
    dem_tiles: list[Path]
    waterways: gpd.GeoSeries  # EPSG:32632
    municipalities: gpd.GeoDataFrame  # EPSG:4326 con le caratteristiche comunali
    sources: dict

    def __post_init__(self) -> None:
        self._tree = shapely.STRtree(self.waterways.to_numpy())


def load_context(data_dir: Path, municipalities: gpd.GeoDataFrame, *, download: bool) -> FeatureContext:
    raw = data_dir / "raw" / "emilia-romagna"
    model_dir = data_dir / "processed" / "emilia-romagna" / "model"
    pbf = raw / "emilia_romagna.osm.pbf"
    tiles, tile_records = ensure_dem(raw, municipalities.total_bounds, download=download, data_dir=data_dir)
    waterways = read_waterways(pbf, model_dir / "waterways.gpkg")
    ispra = data_dir / "A_territorio" / "ispra_consumo_suolo_2026.xlsx"
    soil = read_soil_consumption(ispra)
    table = municipalities[["municipality_id", "aridp3_p", "aridp2_p", "aridp1_p", "geometry"]].rename(columns={
        "aridp3_p": "idrogeo_p3_pct", "aridp2_p": "idrogeo_p2_pct", "aridp1_p": "idrogeo_p1_pct",
    }).merge(soil, on="municipality_id", how="left")
    return FeatureContext(
        dem_tiles=tiles,
        waterways=waterways.to_crs(METRIC_CRS).geometry,
        municipalities=table,
        sources={
            "dem": {"product": "Copernicus DEM GLO-30 (DSM)", "tiles": tile_records},
            "waterways": {"source": "OpenStreetMap", "filter": "waterway=river|canal|stream", "count": len(waterways),
                          **source_file(pbf, data_dir)},
            "soil_consumption": {**source_file(ispra, data_dir), "derived": "2025 meno incrementi netti 2022-2025",
                                 "municipalities": int(soil["municipality_id"].nunique())},
            "idrogeo": {"fields": ["aridp3_p", "aridp2_p", "aridp1_p"], "layer": "municipalities"},
        },
    )


def build_features(points: gpd.GeoSeries, context: FeatureContext) -> pd.DataFrame:
    """Caratteristiche per punti in EPSG:4326. Ritorna un DataFrame allineato all'ordine dei punti."""
    points = points.to_crs("EPSG:4326")
    lons, lats = points.x.to_numpy(), points.y.to_numpy()
    elevation, slope = sample_dem(context.dem_tiles, lons, lats)

    metric = points.to_crs(METRIC_CRS).to_numpy()
    nearest_points, nearest_lines = context._tree.query_nearest(metric, all_matches=False)
    order = np.argsort(nearest_points)
    nearest_lines = nearest_lines[order]
    lines = context.waterways.to_numpy()[nearest_lines]
    shortest = shapely.shortest_line(metric, lines)
    distance = shapely.length(shortest)
    river_points = gpd.GeoSeries(shapely.get_point(shortest, 1), crs=METRIC_CRS).to_crs("EPSG:4326")
    river_elevation, _ = sample_dem(context.dem_tiles, river_points.x.to_numpy(), river_points.y.to_numpy())

    admin = gpd.GeoDataFrame({"order": np.arange(len(points))}, geometry=points.to_numpy(), crs="EPSG:4326")
    joined = admin.sjoin(context.municipalities, predicate="within", how="left").drop_duplicates("order").sort_values("order")
    frame = pd.DataFrame({
        "elevation_m": elevation,
        "slope_deg": slope,
        "dist_waterway_m": distance,
        "rel_height_m": elevation - river_elevation,
        "idrogeo_p3_pct": joined["idrogeo_p3_pct"].to_numpy(dtype=float),
        "idrogeo_p2_pct": joined["idrogeo_p2_pct"].to_numpy(dtype=float),
        "idrogeo_p1_pct": joined["idrogeo_p1_pct"].to_numpy(dtype=float),
        "soil_consumed_2022_pct": joined["soil_consumed_2022_pct"].to_numpy(dtype=float),
    })
    assert tuple(frame.columns) == FEATURES
    assert not any(word in column for column in frame.columns for word in FORBIDDEN)
    return frame
