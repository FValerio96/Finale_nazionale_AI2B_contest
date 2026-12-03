"""Rete AT ricostruita da OSM e livello 2 (D7, `rule:upstream_isolation_v1`).

Le linee ≥ 132 kV si agganciano alle sottostazioni con estremi e vertici dentro il poligono o entro 50 m.
Le tratte che si toccano in un nodo OSM si uniscono; un `hv_link` collega due sottostazioni raggiunte
dalla stessa catena di tratte senza attraversare un'altra sottostazione.
"""
import json
import re
from collections import defaultdict

import geopandas as gpd
import networkx as nx
import shapely

METRIC_CRS = "EPSG:32632"
PUBLIC_OPERATORS = re.compile(r"terna|enel|e-distribuzione|rfi|hera|inrete|unareti|ireti|areti", re.IGNORECASE)
PUBLIC_NAMES = re.compile(r"stazione|terna|enel|cabina primaria|\bcp\b|\bse\b|\bsse\b", re.IGNORECASE)


def private_hv_station(record: dict) -> bool:
    """Stazione di trasmissione probabilmente privata (connessione di un impianto): da confermare a mano."""
    if record.get("substation_type") != "trasmissione":
        return False
    operator = record.get("operator") if isinstance(record.get("operator"), str) else ""
    name = record.get("name") if isinstance(record.get("name"), str) else ""
    return not PUBLIC_OPERATORS.search(operator) and not PUBLIC_NAMES.search(name)


def build_hv_links(lines: gpd.GeoDataFrame, substations: gpd.GeoDataFrame, *, min_voltage: int = 132_000,
                   snap_m: float = 50) -> tuple[list[dict], dict]:
    """`lines`: line_id, max_voltage_v, node_refs, geometry. `substations`: asset_id, geometry (EPSG:4326)."""
    hv = lines.loc[lines["max_voltage_v"].fillna(0) >= min_voltage].reset_index(drop=True)
    if hv.empty or substations.empty:
        return [], {"hv_lines": len(hv), "hv_links": 0}
    metric_lines = hv.to_crs(METRIC_CRS)
    stations = substations.to_crs(METRIC_CRS).reset_index(drop=True)
    tree = shapely.STRtree(stations.geometry.to_numpy())
    station_ids = stations["asset_id"].to_numpy()

    graph = nx.Graph()
    line_hits = defaultdict(set)
    for row, metric in zip(hv.itertuples(index=False), metric_lines.geometry, strict=True):
        refs = json.loads(row.node_refs)
        vertices = shapely.points(shapely.get_coordinates(metric))
        query_vertex, query_station = tree.query(vertices, predicate="dwithin", distance=snap_m)
        hits = defaultdict(list)
        for vertex, station in zip(query_vertex, query_station, strict=True):
            hits[int(vertex)].append(station_ids[station])
        # Sequenza di fermate lungo la linea: estremi (nodi OSM) e sottostazioni agganciate, nell'ordine.
        stops = [f"n:{refs[0]}"]
        for vertex in range(len(refs)):
            for station in sorted(hits.get(vertex, [])):
                stop = f"s:{station}"
                if stops[-1] != stop:
                    stops.append(stop)
                line_hits[row.line_id].add(station)
        if stops[-1] != f"n:{refs[-1]}":
            stops.append(f"n:{refs[-1]}")
        for a, b in zip(stops, stops[1:]):
            if a == b:
                continue
            if graph.has_edge(a, b):
                graph[a][b]["lines"].add(row.line_id)
            else:
                graph.add_edge(a, b, lines={row.line_id})

    links = {}
    for start in [node for node in graph if node.startswith("s:")]:
        seen = {start}
        frontier = [start]
        via = {start: set()}
        while frontier:
            current = frontier.pop()
            for neighbour in graph.neighbors(current):
                if neighbour in seen:
                    continue
                seen.add(neighbour)
                via[neighbour] = via[current] | graph[current][neighbour]["lines"]
                if neighbour.startswith("s:"):
                    pair = tuple(sorted([start[2:], neighbour[2:]]))
                    links.setdefault(pair, set()).update(via[neighbour])
                    continue  # non si attraversa un'altra sottostazione
                frontier.append(neighbour)

    voltage = dict(zip(hv["line_id"], hv["max_voltage_v"], strict=True))
    result = [
        {"a": a, "b": b, "line_ids": sorted(ids), "max_voltage_v": int(max(voltage[i] for i in ids)),
         "method": "osm_hv_lines", "rule": "rule:upstream_isolation_v1"}
        for (a, b), ids in sorted(links.items())
    ]
    connected = {station for link in result for station in (link["a"], link["b"])}
    return result, {
        "hv_lines": len(hv),
        "hv_lines_touching_substations": len(line_hits),
        "hv_links": len(result),
        "substations_with_hv_link": len(connected),
    }


def upstream_states(hv_graph: nx.Graph, eligible: list[str], sources: set[str], unavailable: set[str],
                    unknown: set[str]) -> dict[str, dict]:
    """BFS di isolamento ottimista e pessimista verso le sorgenti (guida §3.5, livello 2)."""
    optimistic = hv_graph.subgraph([n for n in hv_graph if n not in unavailable])
    pessimistic = hv_graph.subgraph([n for n in hv_graph if n not in unavailable and n not in unknown])
    reach_optimistic = _reachable(optimistic, [s for s in sources if s in optimistic])
    reach_pessimistic = _reachable(pessimistic, [s for s in sources if s in pessimistic])
    states = {}
    for cabin in eligible:
        if cabin in unavailable:
            states[cabin] = {"state": "not_needed"}
        elif cabin not in hv_graph or hv_graph.degree(cabin) == 0:
            states[cabin] = {"state": "not_evaluated", "issue": "no_hv_connection"}
        elif cabin in reach_pessimistic:
            states[cabin] = {"state": "connected", "path": reach_pessimistic[cabin]}
        elif cabin not in reach_optimistic:
            states[cabin] = {"state": "isolated"}
        else:
            states[cabin] = {"state": "unknown", "issue": "upstream_status_unknown", "path": reach_optimistic[cabin]}
    return states


def _reachable(graph: nx.Graph, sources: list[str]) -> dict[str, list[str]]:
    """Nodi raggiungibili da almeno una sorgente, con il percorso più corto (dal nodo alla sorgente)."""
    if not sources:
        return {}
    paths = nx.multi_source_dijkstra_path(graph, sources, weight=None)
    return {node: list(reversed(path)) for node, path in paths.items()}


def hv_graph_from_links(links: list[dict], nodes) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    for link in links:
        graph.add_edge(link["a"], link["b"], line_ids=link["line_ids"], max_voltage_v=link["max_voltage_v"])
    return graph


def summary_by_type(substations: gpd.GeoDataFrame, links: list[dict]) -> dict:
    connected = {station for link in links for station in (link["a"], link["b"])}
    table = {}
    for kind, group in substations.groupby("substation_type"):
        ids = set(group["asset_id"])
        table[kind] = {"total": len(ids), "with_hv_link": len(ids & connected),
                       "share": round(len(ids & connected) / len(ids), 3) if ids else None}
    return table


def isolated_by_source(hv_graph: nx.Graph, source: str, sources: set[str], eligible: list[str]) -> list[str]:
    """Primarie che perdono ogni sorgente se `source` è fuori servizio (caso T7)."""
    states = upstream_states(hv_graph, eligible, sources - {source}, {source}, set())
    baseline = upstream_states(hv_graph, eligible, sources, set(), set())
    return sorted(k for k, v in states.items() if v["state"] == "isolated" and baseline[k]["state"] == "connected")

