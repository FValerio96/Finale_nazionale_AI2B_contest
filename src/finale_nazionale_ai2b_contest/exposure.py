import json
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
from shapely import STRtree

from .prepare import REGION_SLUG
from .sources import write_json

STATES = ("flooded_area", "flood_trace", "not_detected", "unknown")


def prepare_exposure(data_dir: Path) -> Path:
    output = data_dir / "processed" / REGION_SLUG
    report = json.loads((output / "ingestion_report.json").read_text(encoding="utf-8"))
    package = output / report["output"]["file"]
    snapshots, features, sources = build_exposure(package, report["copernicus"]["products"])
    target = output / "exposure.json"
    write_json(target, {
        "source_sha256": report["output"]["sha256"],
        "version": "exposure-v2",
        "snapshots": snapshots,
        "features": features,
        "coverage_sources": sources,
    })
    return target


def build_exposure(package: Path, products: list[dict]) -> tuple[dict, dict, dict]:
    assets = gpd.read_file(package, layer="osm_assets", columns=["asset_id"])
    floods = gpd.read_file(package, layer="ems_floods", columns=["snapshot_id", "feature_id", "class", "acquisition_at"])
    coverage = gpd.read_file(package, layer="ems_coverage", columns=["snapshot_id", "source_id"])
    if not (assets.crs == floods.crs == coverage.crs):
        raise ValueError("CRS incompatibili tra infrastrutture, allagamento e copertura")

    asset_ids = assets["asset_id"].to_numpy()
    index = STRtree(assets.geometry.to_numpy())
    snapshots, features, sources = {}, {}, {}
    for product in products:
        if product["status"] != "available":
            continue
        snapshot_id = product["snapshot_id"]
        dates = {item["source_id"]: item["acquisition_at"] for item in product.get("post_event_sources", [])}
        latest = max((value for value in dates.values() if value), default=None)
        event = floods.loc[floods["snapshot_id"].eq(snapshot_id)]
        masks = coverage.loc[coverage["snapshot_id"].eq(snapshot_id)]
        flooded = asset_matches(index, asset_ids, event.loc[event["class"].eq("flooded_area")], "feature_id", "intersects")
        traces = asset_matches(index, asset_ids, event.loc[event["class"].eq("flood_trace")], "feature_id", "intersects")
        snapshots[snapshot_id] = {
            "flood_intersections": flooded,
            "trace_intersections": traces,
            "assessed_coverage": asset_matches(index, asset_ids, masks, "source_id", "covers"),
        }
        used = {key for values in (*flooded.values(), *traces.values()) for key in values}
        selected = event.loc[event["feature_id"].isin(used)]
        for feature_id, kind, acquisition in zip(selected["feature_id"], selected["class"], selected["acquisition_at"], strict=True):
            acquired = acquisition if isinstance(acquisition, str) and acquisition else None
            features[feature_id] = {
                "snapshot_id": snapshot_id,
                "class": kind,
                # Senza data per immagine si usa l'ultima acquisizione post-evento del prodotto.
                "acquisition_at": acquired or latest,
                "acquisition_estimated": acquired is None,
            }
        sources[snapshot_id] = {str(key): value for key, value in sorted(dates.items())}
    return snapshots, features, sources


def asset_matches(index: STRtree, asset_ids, geodata: gpd.GeoDataFrame, reference: str, predicate: str) -> dict:
    shape_indices, asset_indices = index.query(geodata.geometry.to_numpy(), predicate=predicate)
    references = geodata[reference].to_list()
    matches = defaultdict(set)
    for shape_index, asset_index in zip(shape_indices, asset_indices, strict=True):
        matches[asset_ids[asset_index]].add(references[shape_index])
    return {asset_id: sorted(values) for asset_id, values in sorted(matches.items())}


def direct_exposure(asset_id: str, exposure: dict) -> dict:
    """Stato osservato con precedenza flooded_area > flood_trace > not_detected > unknown (§3.6)."""
    flooded = exposure.get("flood_intersections", {}).get(asset_id, [])
    traces = exposure.get("trace_intersections", {}).get(asset_id, [])
    assessed = exposure.get("assessed_coverage", {}).get(asset_id, [])
    if flooded:
        state = "flooded_area"
    elif traces:
        state = "flood_trace"
    elif assessed:
        state = "not_detected"
    else:
        state = "unknown"
    return {"state": state, "flood_feature_ids": flooded, "trace_feature_ids": traces, "coverage_source_ids": assessed}


def replay_exposure(document: dict, activation: str, day: str) -> dict:
    """Unione cumulativa dei prodotti di un'attivazione acquisiti fino alla fine del giorno `day` (AAAA-MM-GG)."""
    features = document.get("features", {})
    sources = document.get("coverage_sources", {})
    merged = {"flood_intersections": defaultdict(set), "trace_intersections": defaultdict(set),
              "assessed_coverage": defaultdict(set)}
    for snapshot_id, exposure in document["snapshots"].items():
        if not snapshot_id.startswith(activation + "-"):
            continue
        for key in ("flood_intersections", "trace_intersections"):
            for asset_id, ids in exposure.get(key, {}).items():
                for feature_id in ids:
                    acquired = features.get(feature_id, {}).get("acquisition_at")
                    if acquired and acquired[:10] <= day:
                        merged[key][asset_id].add(feature_id)
        dates = sources.get(snapshot_id, {})
        for asset_id, ids in exposure.get("assessed_coverage", {}).items():
            for source_id in ids:
                acquired = dates.get(str(source_id))
                if acquired and acquired[:10] <= day:
                    merged["assessed_coverage"][asset_id].add(f"{snapshot_id}:{source_id}")
    return {key: {asset: sorted(values) for asset, values in table.items()} for key, table in merged.items()}


def replay_days(document: dict, activation: str) -> list[str]:
    days = {
        value[:10]
        for snapshot_id, dates in document.get("coverage_sources", {}).items()
        if snapshot_id.startswith(activation + "-")
        for value in dates.values() if value
    }
    return sorted(days)


def replay_products(document: dict, activation: str, day: str) -> set[str]:
    return {
        snapshot for snapshot, dates in document.get("coverage_sources", {}).items()
        if snapshot.startswith(activation + "-") and any(value and value[:10] <= day for value in dates.values())
    } | {
        feature["snapshot_id"] for feature in document.get("features", {}).values()
        if feature["snapshot_id"].startswith(activation + "-")
        and (acquired := feature.get("acquisition_at")) and acquired[:10] <= day
    }
