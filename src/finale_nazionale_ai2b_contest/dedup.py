"""Deduplicazione degli elementi OSM (D5).

Regole (guida §4, D5; soglie in config/scoring.toml):
- stessa categoria, stesso nome normalizzato, distanza ≤ 50 m → fusione;
- sottostazione senza tipo entro 25 m da una primaria → fusa nella primaria;
- altre coppie della stessa categoria entro 50 m → issue `possible_duplicate`;
- nomi in conflitto con la categoria («CRA», «casa di riposo», «118», «AVIS»…) → issue `category_conflict_name`.
Rappresentante: relation, poi way, poi node, poi ID numerico minore; gli altri ID vanno in `aliases`.
"""
import json
import re
import unicodedata

import geopandas as gpd
import numpy as np
import shapely

TYPE_RANK = {"relation": 0, "way": 1, "node": 2}
CONFLICTS = {
    "hospital": re.compile(r"\b(cra|casa di riposo|casa protetta|rsa|residenza|118|avis|croce rossa|pubblica assistenza|guardia medica|poliambulatorio|farmacia|veterinari\w*)\b"),
    "nursing_home": re.compile(r"\b(ospedale|scuola|asilo|118|avis)\b"),
    "school": re.compile(r"\b(ospedale|cra|casa di riposo|118|avis|universit\w*)\b"),
}


def normalize_name(name) -> str:
    if not isinstance(name, str):
        return ""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().casefold()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def representative_key(asset_id: str) -> tuple[int, int]:
    osm_type, osm_id = asset_id.split("/")
    return TYPE_RANK[osm_type], int(osm_id)


class _Union:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # Il rappresentante è sempre quello con la chiave minore.
        if representative_key(rb) < representative_key(ra):
            ra, rb = rb, ra
        self.parent[rb] = ra


def deduplicate(assets: gpd.GeoDataFrame, *, same_name_m: float = 50, untyped_to_primary_m: float = 25,
                possible_m: float = 50) -> tuple[gpd.GeoDataFrame, dict]:
    """`assets` deve avere `asset_id`, `category`, `name`, `substation_type`, `geometry` (EPSG:4326)."""
    frame = assets.reset_index(drop=True)
    metric = frame.to_crs("EPSG:32632").geometry.to_numpy()
    ids = frame["asset_id"].to_numpy()
    categories = frame["category"].to_numpy()
    names = np.array([normalize_name(name) for name in frame["name"]])
    types = frame["substation_type"].to_numpy()
    tree = shapely.STRtree(metric)
    left, right = tree.query(metric, predicate="dwithin", distance=max(same_name_m, untyped_to_primary_m, possible_m))
    keep = left < right
    left, right = left[keep], right[keep]
    distances = shapely.distance(metric[left], metric[right])

    union = _Union(ids)
    merges, possible = [], []
    for i, j, distance in zip(left, right, distances, strict=True):
        a, b = ids[i], ids[j]
        same_category = categories[i] == categories[j]
        if same_category and names[i] and names[i] == names[j] and distance <= same_name_m:
            union.union(a, b)
            merges.append({"rule": "same_name", "ids": sorted([a, b]), "distance_m": round(float(distance), 1)})
            continue
        if categories[i] == categories[j] == "substation" and distance <= untyped_to_primary_m:
            if {types[i], types[j]} == {"primaria", "senza_tipo"}:
                pair = {types[i]: a, types[j]: b}
                primary, untyped = pair["primaria"], pair["senza_tipo"]
                # La primaria resta il rappresentante, anche se è un nodo.
                root_primary, root_untyped = union.find(primary), union.find(untyped)
                if root_primary != root_untyped:
                    union.parent[root_untyped] = root_primary
                merges.append({"rule": "untyped_into_primary", "ids": [primary, untyped], "distance_m": round(float(distance), 1)})
                continue
        if same_category and distance <= possible_m:
            possible.append((a, b, round(float(distance), 1)))

    roots = np.array([union.find(asset_id) for asset_id in ids])
    aliases = {}
    for asset_id, root in zip(ids, roots, strict=True):
        if asset_id != root:
            aliases.setdefault(root, []).append(asset_id)

    issues = {asset_id: [] for asset_id in ids}
    for a, b, _ in possible:
        ra, rb = union.find(a), union.find(b)
        if ra != rb:
            issues[ra].append("possible_duplicate")
            issues[rb].append("possible_duplicate")
    conflicts = []
    for asset_id, category, name in zip(ids, categories, frame["name"], strict=True):
        pattern = CONFLICTS.get(category)
        if pattern and pattern.search(normalize_name(name)):
            issues[union.find(asset_id)].append("category_conflict_name")
            conflicts.append({"asset_id": asset_id, "category": category, "name": name})

    kept = frame.loc[roots == ids].copy()
    kept["aliases"] = [json.dumps(sorted(aliases.get(key, []), key=representative_key)) for key in kept["asset_id"]]
    kept["data_issues"] = [json.dumps(sorted(set(issues[key]))) for key in kept["asset_id"]]
    report = {
        "rules": {"same_name_m": same_name_m, "untyped_to_primary_m": untyped_to_primary_m, "possible_duplicate_m": possible_m},
        "input_records": len(frame),
        "output_records": len(kept),
        "merged_records": int(len(frame) - len(kept)),
        "merge_groups": [
            {"representative": root, "aliases": sorted(values, key=representative_key)}
            for root, values in sorted(aliases.items())
        ],
        "merges": merges,
        "possible_duplicates": [{"ids": [a, b], "distance_m": d} for a, b, d in possible if union.find(a) != union.find(b)],
        "category_conflicts": conflicts,
    }
    return kept.reset_index(drop=True), report
