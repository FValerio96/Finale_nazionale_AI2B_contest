import json
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import networkx as nx
import shapely

from .exposure import direct_exposure
from .prepare import REGION_SLUG
from .sources import write_json

CRITICALITY = {"hospital": 1.0, "nursing_home": 0.9, "school": 0.6}
GRAPH_VERSION = "proximity-v1"
SCORE_VERSION = "weighted-association-v1"
DEMO_SNAPSHOT = "EMSR664-106-v1"


def prepare_graph(data_dir: Path) -> Path:
    output = data_dir / "processed" / REGION_SLUG
    report = read_json(output / "ingestion_report.json")
    assets = gpd.read_file(output / report["output"]["file"], layer="osm_assets", columns=["asset_id", "category"])
    edges = candidate_edges(assets)
    target = output / "graph.json"
    write_json(target, {
        "source_sha256": report["output"]["sha256"],
        "version": GRAPH_VERSION,
        "max_distance_m": 5000,
        "max_candidates": 3,
        "edges": edges,
    })
    return target


def candidate_edges(assets: gpd.GeoDataFrame, max_distance: float = 5000, limit: int = 3) -> list[dict]:
    points = assets.to_crs("EPSG:32632")
    points = points.set_geometry(points.geometry.representative_point()).sort_values("asset_id")
    cabins = points.loc[points["category"].eq("substation")]
    structures = points.loc[~points["category"].eq("substation")]
    cabin_points = cabins.geometry.to_numpy()
    search = shapely.STRtree(cabin_points)
    cabin_ids = cabins["asset_id"].to_numpy()
    edges = []
    for row in structures.itertuples(index=False):
        nearby = search.query(row.geometry, predicate="dwithin", distance=max_distance)
        distances = shapely.distance(row.geometry, cabin_points[nearby])
        candidates = sorted(zip(distances, cabin_ids[nearby], strict=True))[:limit]
        for distance, cabin_id in candidates:
            edges.append({
                "structure_id": row.asset_id,
                "cabin_id": cabin_id,
                "distance_m": round(float(distance), 1),
                "relative_weight": 1 / len(candidates),
                "method": "proximity",
                "verified": False,
            })
    return edges


@dataclass(frozen=True)
class Scenario:
    snapshot_id: str | None
    unavailable: frozenset[str]
    mode: str
    simulated_intersections: frozenset[str] | None = None


class DominoModel:
    def __init__(self, data_dir: Path):
        output = data_dir / "processed" / REGION_SLUG
        self.report = read_json(output / "ingestion_report.json")
        self.package = output / self.report["output"]["file"]
        exposure = read_json(output / "exposure.json")
        graph_data = read_json(output / "graph.json")
        source = self.report["output"]["sha256"]
        if exposure["source_sha256"] != source or graph_data["source_sha256"] != source:
            raise ValueError("Preparazione aggiornata. Rigenera esposizione e grafo per usare gli stessi dati.")
        self.exposure = exposure["snapshots"]
        self.products = {
            product["snapshot_id"]: product for product in self.report["copernicus"]["products"]
            if product["snapshot_id"] in self.exposure
        }
        self.municipalities = gpd.read_file(self.package, layer="municipalities")
        self.assets = gpd.read_file(self.package, layer="osm_assets")
        names = self.assets["name"].astype(object)
        self.assets["name"] = names.where(names.notna(), None)
        self.records = self.assets.drop(columns=["geometry", "tags"]).set_index("asset_id").to_dict(orient="index")
        self.graph = nx.DiGraph(version=graph_data["version"])
        self.graph.add_nodes_from(self.records)
        for edge in graph_data["edges"]:
            self.graph.add_edge(edge["cabin_id"], edge["structure_id"], **edge)

    def scenario(self, snapshot_id: str | None, cabins: list[str] | None = None) -> Scenario:
        if snapshot_id is not None and snapshot_id not in self.exposure:
            raise ValueError(f"Prodotto EMS sconosciuto: {snapshot_id}")
        if cabins is not None:
            invalid = [cabin_id for cabin_id in cabins if self.records.get(cabin_id, {}).get("category") != "substation"]
            if invalid:
                raise ValueError(f"ID cabina non validi: {', '.join(invalid)}")
            return Scenario(snapshot_id, frozenset(cabins), "manual")
        intersections = self.exposure.get(snapshot_id, {}).get("flood_intersections", {})
        unavailable = (asset_id for asset_id in intersections if self.records[asset_id]["category"] == "substation")
        return Scenario(snapshot_id, frozenset(unavailable), "historical")

    def structures_at_risk(self, municipality_id: str | None, scenario: Scenario, limit: int | None = None) -> list[dict]:
        if municipality_id is not None and municipality_id not in set(self.municipalities["municipality_id"]):
            raise ValueError(f"Codice comunale sconosciuto: {municipality_id}")
        results = []
        for asset_id, record in self.records.items():
            if record["category"] in CRITICALITY and municipality_id in (None, record["municipality_id"]):
                details = self.explain_chain(asset_id, scenario)
                if details["possible_indirect_exposure"] or details["direct_exposure"]["state"] in {"intersected", "simulated_intersection"}:
                    results.append(details)
        results.sort(key=lambda row: (-(row["priority"] or 0), row["structure_id"]))
        return results[:limit]

    def explain_chain(self, structure_id: str, scenario: Scenario) -> dict:
        structure = self.records.get(structure_id, {})
        if structure.get("category") not in CRITICALITY:
            raise ValueError(f"ID struttura sensibile non valido: {structure_id}")
        exposure = self.exposure.get(scenario.snapshot_id, {})
        candidates = []
        for _, _, edge in self.graph.in_edges(structure_id, data=True):
            cabin_id = edge["cabin_id"]
            candidates.append({
                **edge,
                "name": self.records[cabin_id]["name"],
                "assumed_unavailable": cabin_id in scenario.unavailable,
                "direct_exposure": scenario_exposure(cabin_id, scenario, exposure),
            })
        involved = [edge for edge in candidates if edge["assumed_unavailable"]]
        association = sum(edge["relative_weight"] for edge in involved) if candidates else None
        criticality = CRITICALITY[structure["category"]]
        return {
            "structure_id": structure_id,
            "name": structure["name"],
            "category": structure["category"],
            "municipality_id": structure["municipality_id"],
            "direct_exposure": scenario_exposure(structure_id, scenario, exposure),
            "candidates": candidates,
            "criticality": criticality,
            "indirect_exposure": association,
            "possible_indirect_exposure": bool(involved) if candidates else None,
            "all_candidates_involved": len(involved) == len(candidates) if candidates else None,
            "priority": round(100 * criticality * association, 2) if association is not None else None,
            "snapshot_id": scenario.snapshot_id,
            "scenario_mode": scenario.mode,
            "score_version": SCORE_VERSION,
        }

    def simulate_outage(self, cabins: list[str], scenario_id: str | None, limit: int | None = None) -> list[dict]:
        scenario = self.scenario(scenario_id, cabins)
        structures = {structure_id for cabin in scenario.unavailable for structure_id in self.graph.successors(cabin)}
        results = [self.explain_chain(structure_id, scenario) for structure_id in structures]
        return sorted(results, key=lambda row: (-row["priority"], row["structure_id"]))[:limit]

    def cabin_priorities(self, cabins: frozenset[str]) -> list[dict]:
        results = []
        for cabin in sorted(cabins):
            edges = self.graph.out_edges(cabin, data=True)
            score = sum(CRITICALITY[self.records[target]["category"]] * edge["relative_weight"] for _, target, edge in edges)
            results.append({"cabin_id": cabin, "structures": len(edges), "check_priority": round(score, 2)})
        return sorted(results, key=lambda row: (-row["check_priority"], row["cabin_id"]))


def scenario_exposure(asset_id: str, scenario: Scenario, observed: dict) -> dict:
    if scenario.simulated_intersections is None:
        return direct_exposure(asset_id, observed)
    state = "simulated_intersection" if asset_id in scenario.simulated_intersections else "outside_simulated_area"
    return {"state": state, "flood_feature_ids": [], "coverage_source_ids": []}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
