import json
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
from shapely import STRtree

from .prepare import REGION_SLUG
from .sources import write_json


def prepare_exposure(data_dir: Path) -> Path:
    output = data_dir / "processed" / REGION_SLUG
    report = json.loads((output / "ingestion_report.json").read_text(encoding="utf-8"))
    package = output / report["output"]["file"]
    snapshots = build_exposure(package, report["copernicus"]["products"])
    target = output / "exposure.json"
    write_json(target, {"source_sha256": report["output"]["sha256"], "snapshots": snapshots})
    return target


def build_exposure(package: Path, products: list[dict]) -> dict:
    assets = gpd.read_file(package, layer="osm_assets", columns=["asset_id"])
    floods = gpd.read_file(
        package, layer="ems_floods", columns=["snapshot_id", "feature_id"], where="class = 'flooded_area'",
    )
    coverage = gpd.read_file(package, layer="ems_coverage", columns=["snapshot_id", "source_id"])
    if not (assets.crs == floods.crs == coverage.crs):
        raise ValueError("CRS incompatibili tra infrastrutture, allagamento e copertura")

    asset_ids = assets["asset_id"].to_numpy()
    index = STRtree(assets.geometry.to_numpy())
    snapshots = {}
    for product in products:
        if product["status"] != "available":
            continue
        snapshot_id = product["snapshot_id"]
        event = floods.loc[floods["snapshot_id"].eq(snapshot_id)]
        masks = coverage.loc[coverage["snapshot_id"].eq(snapshot_id)]
        snapshots[snapshot_id] = {
            "flood_intersections": asset_matches(index, asset_ids, event, "feature_id", "intersects"),
            "assessed_coverage": asset_matches(index, asset_ids, masks, "source_id", "covers"),
        }
    return snapshots


def asset_matches(index: STRtree, asset_ids, geodata: gpd.GeoDataFrame, reference: str, predicate: str) -> dict:
    shape_indices, asset_indices = index.query(geodata.geometry.to_numpy(), predicate=predicate)
    references = geodata[reference].to_list()
    matches = defaultdict(set)
    for shape_index, asset_index in zip(shape_indices, asset_indices, strict=True):
        matches[asset_ids[asset_index]].add(references[shape_index])
    return {asset_id: sorted(values) for asset_id, values in sorted(matches.items())}


def direct_exposure(asset_id: str, exposure: dict) -> dict:
    intersects = exposure.get("flood_intersections", {}).get(asset_id, [])
    assessed = exposure.get("assessed_coverage", {}).get(asset_id, [])
    if intersects:
        return {"state": "intersected", "flood_feature_ids": intersects, "coverage_source_ids": assessed}
    if assessed:
        return {"state": "not_detected", "flood_feature_ids": [], "coverage_source_ids": assessed}
    return {"state": "unknown", "flood_feature_ids": [], "coverage_source_ids": []}
