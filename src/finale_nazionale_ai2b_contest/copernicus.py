import json
from collections import Counter
from datetime import datetime, time
from pathlib import Path
from urllib.parse import urlparse
from zipfile import BadZipFile, ZipFile

import geopandas as gpd
import pandas as pd
import shapely
from pyogrio.errors import DataSourceError

from .sources import download_missing, source_file

ACTIVATIONS = ("EMSR659", "EMSR664")
API_URL = "https://rapidmapping.emergency.copernicus.eu/backend/dashboard-api/public-activations/?code="
ATTRIBUTION = "Copernicus Emergency Management Service (© 2023 European Union)"
FLOOD_CLASSES = {"Flooded area": "flooded_area", "Flood trace": "flood_trace"}
CRS = "EPSG:4326"


def read_copernicus(data_dir: Path, cache: Path, region, *, download: bool):
    catalogs = []
    catalog_issues = []
    products = []
    observations = []
    coverage = []
    for code in ACTIVATIONS:
        catalog = cache / f"{code}.json"
        url = API_URL + code
        try:
            if download:
                download_missing(url, catalog)
            response = json.loads(catalog.read_text(encoding="utf-8"))
            activation = next(item for item in response["results"] if item["code"] == code)
            catalogs.append({**source_file(catalog, data_dir), "url": url, "activation": code})
        except (OSError, ValueError, KeyError, StopIteration) as error:
            catalog_issues.append({"activation": code, "error": str(error) or "Attivazione assente"})
            continue

        for area in sorted(activation["aois"], key=lambda item: item["number"]):
            for product in sorted(area["products"], key=lambda item: item["id"]):
                version = product["version"]
                archive_url = product.get("downloadPath")
                metadata = {
                    "activation": code,
                    "aoi_id": area["number"],
                    "aoi_name": area["name"],
                    "product_id": product["id"],
                    "product_type": product["type"],
                    "monitoring_number": product["monitoringNumber"],
                    "version": version["number"],
                    "delivery_status": version["statusCode"],
                    "url": archive_url or None,
                    "snapshot_id": f"{code}-{product['id']}-v{version['number']}",
                }
                products.append(metadata)
                if version["statusCode"] != "F" or not archive_url:
                    metadata["status"] = "no_delivered_archive"
                    continue

                archive = cache / Path(urlparse(archive_url).path).name
                try:
                    if download:
                        download_missing(archive_url, archive)
                    metadata.update(source_file(archive, data_dir))
                    flood, masks, details = read_product(
                        archive, metadata["snapshot_id"], region, monitoring=bool(product["monitoringNumber"]),
                    )
                except (OSError, BadZipFile, DataSourceError, ValueError, KeyError, shapely.GEOSException) as error:
                    metadata.update(status="archive_unusable", error=str(error))
                    continue

                metadata.update(details)
                observations.append(flood)
                coverage.extend(masks)

    floods = gpd.GeoDataFrame(pd.concat(observations, ignore_index=True), crs=CRS) if observations else empty_layer()
    footprints = gpd.GeoDataFrame(coverage, geometry="geometry", crs=CRS) if coverage else empty_layer()
    counts = Counter(product["status"] for product in products)
    return floods, footprints, {
        "attribution": ATTRIBUTION,
        "catalogs": catalogs,
        "catalog_issues": catalog_issues,
        "products": products,
        "by_status": dict(sorted(counts.items())),
        "flooded_areas": int(floods["class"].eq("flooded_area").sum()) if len(floods) else 0,
        "flood_traces": int(floods["class"].eq("flood_trace").sum()) if len(floods) else 0,
        "coverage_records": len(footprints),
    }


def read_product(archive: Path, snapshot_id: str, region, *, monitoring: bool):
    with ZipFile(archive) as source:
        members = source.namelist()

    def layer(name: str, extension: str = ".shp"):
        member = next((p for p in members if f"_{name}_" in p and p.endswith(extension)), None)
        if member is None:
            raise ValueError(f"Layer {name} assente in {archive.name}")
        return gpd.read_file(f"zip://{archive.resolve()}!{member}")

    area = layer("areaOfInterestA").to_crs(CRS).geometry.make_valid().union_all().intersection(region)
    sources = layer("source", ".dbf")
    post_event = sources.loc[sources["eventphase"].str.casefold().eq("post-event")]
    acquisitions = {
        int(row.src_id): acquisition_time(row.src_date, row.source_tm)
        for row in post_event.itertuples(index=False)
    }

    flood_layer = layer("observedEventA").to_crs(CRS)
    observed_format = "shapefile"
    if not {"notation", "dmg_src_id"}.issubset(flood_layer.columns):
        # Alcuni pacchetti includono uno shapefile senza DBF e un GeoJSON completo.
        flood_layer = layer("observedEventA", ".json").to_crs(CRS)
        observed_format = "geojson"
    flood_layer["geometry"] = flood_layer.geometry.make_valid(method="structure", keep_collapsed=False)
    flood_layer["class"] = flood_layer["notation"].map(FLOOD_CLASSES)
    flood = flood_layer.loc[flood_layer["class"].notna()].copy()
    flood["feature_id"] = [f"{snapshot_id}:{ordinal}" for ordinal in flood.index]
    flood["snapshot_id"] = snapshot_id
    flood["acquisition_at"] = flood["dmg_src_id"].map(acquisitions)
    flood = flood.clip(area, keep_geom_type=True, sort=True) if not area.is_empty else flood.iloc[0:0]
    flood = flood.loc[flood.geom_type.isin(["Polygon", "MultiPolygon"]) & ~flood.is_empty]

    flood_source_ids = set(flood["dmg_src_id"].dropna().astype(int))
    image_layer = layer("imageFootprintA").to_crs(CRS)
    image_layer["geometry"] = image_layer.geometry.make_valid(method="structure", keep_collapsed=False)
    masks = assessed_coverage(image_layer, area, acquisitions, snapshot_id)
    if monitoring and flood_source_ids:
        # Il layer corrente esclude le osservazioni precedenti incluse nello stesso archivio.
        masks = [row for row in masks if row["source_id"] in flood_source_ids]
    footprint_ids = {row["source_id"] for row in masks}
    status = "outside_region" if area.is_empty else "available"
    return flood, masks, {
        "status": status,
        "observed_event_format": observed_format,
        "post_event_sources": [
            {"source_id": int(row.src_id), "name": row.source_nam, "acquisition_at": acquisitions[int(row.src_id)]}
            for row in post_event.itertuples(index=False)
        ],
        "flooded_areas": int(flood["class"].eq("flooded_area").sum()),
        "flood_traces": int(flood["class"].eq("flood_trace").sum()),
        "other_observed_features": int(flood_layer["class"].isna().sum()),
        "coverage_records": len(masks),
        "flood_source_ids_without_coverage": sorted(flood_source_ids - footprint_ids),
    }


def assessed_coverage(images: gpd.GeoDataFrame, area, acquisitions: dict, snapshot_id: str) -> list[dict]:
    footprint = images["obj_type"].str.casefold().eq("image footprint")
    excluded = images.loc[~footprint]
    masks = []
    for source_id, acquired_at in sorted(acquisitions.items()):
        source_footprint = images.loc[footprint & images["or_src_id"].eq(source_id)]
        # Le maschere prive di una sorgente immagine valgono per tutto il prodotto.
        blocked = excluded.loc[
            excluded["or_src_id"].eq(source_id) | ~excluded["or_src_id"].isin(acquisitions)
        ]
        valid = source_footprint.geometry.union_all().intersection(area).difference(blocked.geometry.union_all())
        if not valid.is_empty and valid.area > 0:
            masks.append({
                "snapshot_id": snapshot_id,
                "source_id": source_id,
                "acquisition_at": acquired_at,
                "geometry": valid,
            })
    return masks


def acquisition_time(date: str, clock: str) -> str | None:
    for fmt in ("%d/%m/%Y", "%Y/%m/%d"):
        try:
            day = datetime.strptime(date, fmt).date()
            break
        except (TypeError, ValueError):
            continue
    else:
        return None

    try:
        return datetime.combine(day, time.fromisoformat(clock.removeprefix("T"))).isoformat().replace("+00:00", "Z")
    except (AttributeError, ValueError):
        return day.isoformat()


def empty_layer() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=CRS), crs=CRS)
