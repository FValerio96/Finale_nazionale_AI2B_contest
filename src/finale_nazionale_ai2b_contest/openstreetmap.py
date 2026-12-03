import json
from collections import Counter
from pathlib import Path

import geopandas as gpd
import osmium
import pandas as pd
import shapely

OSM_URL = "https://download.openstreetmap.fr/extracts/europe/italy/emilia_romagna-latest.osm.pbf"
CATEGORIES = ("substation", "hospital", "nursing_home", "school")
SUBSTATION_TYPES = {
    "distribution": "primaria",
    "transmission": "trasmissione",
    "minor_distribution": "secondaria",
}
POWER_LINES = ("line", "minor_line", "cable")


def substation_type(tags: dict) -> str | None:
    """Tipo della sottostazione dal tag `substation` (guida §3.3)."""
    if tags.get("power") != "substation":
        return None
    value = (tags.get("substation") or "").strip().casefold()
    if value in ("", "yes"):
        return "senza_tipo"
    return SUBSTATION_TYPES.get(value, "altro")


def parse_voltages(value: str | None) -> list[int]:
    voltages = []
    for part in (value or "").replace(",", ";").split(";"):
        part = part.strip().lower().removesuffix("v").strip()
        if part.endswith("k"):
            part = part[:-1]
            multiplier = 1000
        else:
            multiplier = 1
        try:
            voltages.append(int(float(part) * multiplier))
        except ValueError:
            continue
    return sorted(set(voltages), reverse=True)


def read_power_lines(path: Path) -> tuple[gpd.GeoDataFrame, dict]:
    """Linee `power=line|minor_line|cable` dallo stesso estratto, con i nodi OSM dei vertici (D7)."""
    tag_filter = osmium.filter.TagFilter(*(("power", kind) for kind in POWER_LINES))
    reader = (
        osmium.FileProcessor(str(path), osmium.osm.NODE | osmium.osm.WAY)
        .with_locations()
        .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
        .with_filter(tag_filter)
    )
    rows = []
    invalid = 0
    for way in reader:
        try:
            coordinates = [(node.lon, node.lat) for node in way.nodes]
            refs = [node.ref for node in way.nodes]
        except osmium.InvalidLocationError:
            invalid += 1
            continue
        if len(coordinates) < 2:
            invalid += 1
            continue
        voltages = parse_voltages(way.tags.get("voltage"))
        rows.append({
            "line_id": f"way/{way.id}",
            "power": way.tags.get("power"),
            "voltage": way.tags.get("voltage"),
            "max_voltage_v": voltages[0] if voltages else None,
            "operator": way.tags.get("operator"),
            "name": way.tags.get("name"),
            "node_refs": json.dumps(refs),
            "geometry": shapely.LineString(coordinates),
        })
    frame = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    known = frame["max_voltage_v"].notna()
    return frame, {
        "records": len(frame),
        "by_power": frame["power"].value_counts().to_dict(),
        "without_voltage": int((~known).sum()),
        "at_least_132kv": int((frame["max_voltage_v"].fillna(0) >= 132_000).sum()),
        "invalid_geometry": invalid,
    }


def asset_category(tags: osmium.osm.TagList) -> str | None:
    if tags.get("power") == "substation":
        return "substation"
    amenity = tags.get("amenity")
    healthcare = tags.get("healthcare")
    if "hospital" in (amenity, healthcare):
        return "hospital"
    if "nursing_home" in (amenity, healthcare, tags.get("social_facility")):
        return "nursing_home"
    if amenity in ("school", "kindergarten"):
        return "school"
    return None


def read_osm_assets(path: Path, municipalities: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict]:
    tag_filter = osmium.filter.TagFilter(
        ("power", "substation"),
        ("amenity", "hospital"), ("healthcare", "hospital"),
        ("amenity", "nursing_home"), ("healthcare", "nursing_home"),
        ("social_facility", "nursing_home"),
        ("amenity", "school"), ("amenity", "kindergarten"),
    )
    reader = osmium.FileProcessor(str(path)).with_areas(tag_filter).with_filter(tag_filter)
    snapshot = reader.header.get("osmosis_replication_timestamp") or None
    geometries = osmium.geom.WKBFactory()
    assets = {}
    geometry_missing = set()

    for element in reader:
        source_type = element.type_str()
        source_id = element.id
        if source_type == "a":
            source_type = "w" if element.from_way() else "r"
            source_id = element.orig_id()
        osm_type = {"n": "node", "w": "way", "r": "relation"}[source_type]
        key = f"{osm_type}/{source_id}"
        try:
            geometry = osm_geometry(element, geometries)
        except (osmium.InvalidLocationError, RuntimeError, shapely.GEOSException):
            geometry = None
        if geometry is None or geometry.is_empty:
            geometry_missing.add(key)
            continue

        # L'area assemblata conserva il perimetro di una way e gli anelli delle relation.
        if key in assets and not element.is_area():
            continue
        assets[key] = {
            "asset_id": key,
            "osm_type": osm_type,
            "osm_id": source_id,
            "category": asset_category(element.tags),
            "substation_type": substation_type(dict(element.tags)),
            "voltage": element.tags.get("voltage"),
            "operator": element.tags.get("operator"),
            "name": element.tags.get("name"),
            "tags": json.dumps(dict(element.tags), ensure_ascii=False, sort_keys=True),
            "geometry_repaired": not geometry.is_valid,
            "snapshot_at": snapshot,
            "geometry": shapely.make_valid(geometry),
        }

    if not assets:
        raise ValueError(f"Nessuna infrastruttura o struttura sensibile in {path}")
    features = gpd.GeoDataFrame(assets.values(), geometry="geometry", crs="EPSG:4326")
    reference_points = features.set_geometry(features.geometry.representative_point())
    admin = municipalities[["municipality_id", "province_id", "geometry"]]
    matches = reference_points.sjoin(admin, predicate="covered_by", how="inner")
    # Una struttura sul confine viene contata una volta, con assegnazione riproducibile.
    assignments = matches.sort_values("municipality_id").drop_duplicates("asset_id")
    regional_assets = features.merge(
        assignments[["asset_id", "municipality_id", "province_id"]],
        on="asset_id", validate="one_to_one",
    ).sort_values("asset_id", ignore_index=True)
    if regional_assets.empty:
        raise ValueError(f"Nessun elemento OSM ricade nei comuni dell’Emilia-Romagna in {path}")

    provinces = sorted(admin["province_id"].unique())
    counts = pd.crosstab(regional_assets["province_id"], regional_assets["category"])
    counts = counts.reindex(index=provinces, columns=CATEGORIES, fill_value=0)
    return regional_assets, {
        "snapshot_at": snapshot,
        "replication_sequence": reader.header.get("osmosis_replication_sequence_number") or None,
        "records_in_region": len(regional_assets),
        "by_category": {category: int(counts[category].sum()) for category in CATEGORIES},
        "by_province": counts.astype(int).to_dict(orient="index"),
        "geometry_repaired": int(features["geometry_repaired"].sum()),
        "geometry_missing": len(geometry_missing - assets.keys()),
        "geometry_missing_examples": sorted(geometry_missing - assets.keys())[:5],
        "unassigned_to_municipality": len(features) - len(regional_assets),
        "multiple_municipalities": len(matches) - len(assignments),
        "municipalities_with_assets": int(regional_assets["municipality_id"].nunique()),
    }


def osm_geometry(element, geometries: osmium.geom.WKBFactory):
    if element.is_node():
        return shapely.from_wkb(geometries.create_point(element))
    if element.is_area():
        return shapely.from_wkb(geometries.create_multipolygon(element))
    if element.is_way():
        return shapely.from_wkb(geometries.create_linestring(element))
    return None
