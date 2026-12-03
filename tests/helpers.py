"""Modelli sintetici per i test del motore (nessun dato reale)."""
import networkx as nx

from finale_nazionale_ai2b_contest.domino import DominoModel


def synthetic_model(records: dict, edges: list[tuple[str, str]], *, exposure: dict | None = None,
                    hv_links: list[tuple[str, str]] = (), sources=(), max_depth: int = 1, policy: str = "gse_rule_v1"):
    """`records`: id → {category, substation_type?, name?}; `edges`: (cabina, struttura) con pesi 1/n."""
    model = DominoModel.__new__(DominoModel)
    model.records = {key: {"name": key, "municipality_id": "037006", "cod_ac": "AC1", "data_issues": [], "aliases": [], **value}
                     for key, value in records.items()}
    model.graph = nx.DiGraph(version="test")
    model.graph.add_nodes_from(model.records)
    counts = {}
    for _, structure in edges:
        counts[structure] = counts.get(structure, 0) + 1
    for cabin, structure in edges:
        model.graph.add_edge(cabin, structure, structure_id=structure, cabin_id=cabin, relative_weight=1 / counts[structure],
                             method="gse_area_primary", policy=policy, distance_m=0.0)
    model.exposure = {"S": exposure or {}}
    model.hv_graph = nx.Graph()
    model.hv_graph.add_nodes_from(key for key, value in model.records.items() if value["category"] == "substation")
    model.hv_graph.add_edges_from(hv_links)
    model.sources = frozenset(sources)
    model.max_depth = max_depth
    model.policy = policy
    model._upstream_cache = {}
    return model
