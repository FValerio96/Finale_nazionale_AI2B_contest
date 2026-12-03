import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean

import geopandas as gpd
import networkx as nx
import shapely

from .config import scoring_config
from .exposure import direct_exposure, replay_exposure
from .power_lines import build_hv_links, hv_graph_from_links, isolated_by_source, summary_by_type, upstream_states
from .prepare import REGION_SLUG
from .sources import write_json

CONFIG = scoring_config()
CRITICALITY = dict(CONFIG["criticality"])
GRAPH_VERSION = "domino-graph-v2"
SCORE_VERSION = "priority-v2"
POLICIES = ("gse_rule_v1", "proximity_v1")
DEFAULT_POLICY = CONFIG["candidates"]["default_policy"]
ELIGIBLE = tuple(CONFIG["candidates"]["eligible_types"])
DEMO_SNAPSHOT = "EMSR664-106-v1"
FORMULA = "100 × peso × max(E_dir, E_ind); E_ind = media dei contributi delle candidate (1 indisponibile, 0,5 isolata a monte, 0 disponibile, None sconosciuta)"


def prepare_graph(data_dir: Path) -> Path:
    output = data_dir / "processed" / REGION_SLUG
    report = read_json(output / "ingestion_report.json")
    package = output / report["output"]["file"]
    assets = gpd.read_file(package, layer="osm_assets",
                           columns=["asset_id", "category", "substation_type", "cod_ac", "name", "data_issues"])
    settings = CONFIG["candidates"]
    policies = {}
    for policy in POLICIES:
        edges = candidate_edges(assets, policy, max_distance=settings["proximity_max_distance_m"],
                                limit=settings["proximity_max_candidates"])
        policies[policy] = {"edges": edges, "stats": edge_stats(assets, edges)}

    upstream = CONFIG["upstream"]
    lines = gpd.read_file(package, layer="power_lines")
    substations = assets.loc[assets["category"].eq("substation")]
    links, line_report = build_hv_links(lines, substations[["asset_id", "geometry"]],
                                        min_voltage=upstream["min_line_voltage_v"], snap_m=upstream["snap_distance_m"])
    sources = sorted(set(substations.loc[substations["substation_type"].isin(upstream["source_types"]), "asset_id"])
                     - set(upstream["excluded_sources"]))
    hv = hv_graph_from_links(links, substations["asset_id"])
    eligible = sorted(substations.loc[substations["substation_type"].isin(ELIGIBLE), "asset_id"])
    by_type = summary_by_type(substations, links)
    private = sorted(substations.loc[substations["data_issues"].str.contains("private_hv_station", na=False), "asset_id"])
    canala = "relation/20297678"
    line_report.update({
        "by_substation_type": by_type,
        "primary_share_with_hv_link": by_type.get("primaria", {}).get("share"),
        "target_primary_share": 0.8,
        "sources": len(sources),
        "excluded_sources": upstream["excluded_sources"],
        "private_hv_station_candidates": private,
        "isolated_by_source_outage": {canala: isolated_by_source(hv, canala, set(sources), eligible)} if canala in hv else {},
    })
    target = output / "graph.json"
    write_json(target, {
        "source_sha256": report["output"]["sha256"],
        "version": GRAPH_VERSION,
        "default_policy": DEFAULT_POLICY,
        "parameters": {"proximity_max_distance_m": settings["proximity_max_distance_m"],
                       "proximity_max_candidates": settings["proximity_max_candidates"],
                       "eligible_types": list(ELIGIBLE), "upstream": upstream},
        "policies": policies,
        "edges": policies[DEFAULT_POLICY]["edges"],
        "hv_links": links,
        "sources": sources,
        "power_lines_report": line_report,
    })
    return target


def substation_types(assets: gpd.GeoDataFrame):
    if "substation_type" in assets:
        return assets["substation_type"].astype(object).where(assets["substation_type"].notna(), None)
    return assets["category"].map(lambda category: "senza_tipo" if category == "substation" else None)


def candidate_edges(assets: gpd.GeoDataFrame, policy: str = "proximity_v1", max_distance: float = 5000,
                    limit: int = 3) -> list[dict]:
    """Archi struttura ← cabina candidata per la politica scelta (guida §3.4).

    `gse_rule_v1`: primarie nella stessa area GSE; se non ce ne sono, sottostazioni senza tipo; altrimenti nessuna.
    Fuori dalle aree GSE disponibili vale la prossimità, con l'issue `not_in_gse_area`.
    `proximity_v1`: fino a `limit` primarie o senza tipo entro `max_distance` metri.
    """
    if policy not in POLICIES:
        raise ValueError(f"Politica sconosciuta: {policy}")
    points = assets.to_crs("EPSG:32632")
    points = points.set_geometry(points.geometry.representative_point()).sort_values("asset_id").copy()
    points["substation_type"] = substation_types(points)
    if "cod_ac" not in points:
        points["cod_ac"] = None
    # Con le stringhe di pandas 3 un None diventerebbe NaN: si passa a object.
    points["cod_ac"] = points["cod_ac"].astype(object).where(points["cod_ac"].notna(), None)
    cabins = points.loc[points["category"].eq("substation") & points["substation_type"].isin(ELIGIBLE)]
    structures = points.loc[points["category"].isin(CRITICALITY)]
    cabin_points = cabins.geometry.to_numpy()
    search = shapely.STRtree(cabin_points)
    cabin_ids = cabins["asset_id"].to_numpy()
    by_area = {}
    for row in cabins.itertuples(index=False):
        by_area.setdefault(row.cod_ac, {}).setdefault(row.substation_type, []).append(row)

    edges = []
    for row in structures.itertuples(index=False):
        chosen, method = [], "proximity"
        if policy == "gse_rule_v1" and row.cod_ac is not None:
            area = by_area.get(row.cod_ac, {})
            if area.get("primaria"):
                chosen, method = area["primaria"], "gse_area_primary"
            elif area.get("senza_tipo"):
                chosen, method = area["senza_tipo"], "gse_area_untyped"
            else:
                continue  # nessuna candidata nell'area: priorità sconosciuta
            pairs = sorted((float(shapely.distance(row.geometry, cabin.geometry)), cabin.asset_id, cabin) for cabin in chosen)
        else:
            nearby = search.query(row.geometry, predicate="dwithin", distance=max_distance)
            distances = shapely.distance(row.geometry, cabin_points[nearby])
            ranked = sorted(zip(distances, cabin_ids[nearby], nearby, strict=True))[:limit]
            pairs = [(float(d), cabin_id, cabins.iloc[index]) for d, cabin_id, index in ranked]
            if policy == "gse_rule_v1":
                method = "proximity_fallback"
        for distance, cabin_id, cabin in pairs:
            edges.append({
                "structure_id": row.asset_id,
                "cabin_id": cabin_id,
                "distance_m": round(distance, 1),
                "relative_weight": 1 / len(pairs),
                "method": method,
                "policy": policy,
                "cod_ac": row.cod_ac,
                "substation_type": cabin.substation_type,
                "verified": False,
            })
    return edges


def edge_stats(assets: gpd.GeoDataFrame, edges: list[dict]) -> dict:
    structures = assets.loc[assets["category"].isin(CRITICALITY), "asset_id"]
    counts = {}
    for edge in edges:
        counts[edge["structure_id"]] = counts.get(edge["structure_id"], 0) + 1
    values = [counts.get(asset_id, 0) for asset_id in structures]
    methods = {}
    for edge in edges:
        methods[edge["method"]] = methods.get(edge["method"], 0) + 1
    return {
        "structures": len(values),
        "with_0_candidates": sum(v == 0 for v in values),
        "with_1_candidate": sum(v == 1 for v in values),
        "with_more_candidates": sum(v > 1 for v in values),
        "edges_by_method": methods,
    }


@dataclass(frozen=True)
class Scenario:
    snapshot_id: str | None
    unavailable: frozenset[str]
    mode: str
    simulated_intersections: frozenset[str] | None = None
    replay: tuple[str, str] | None = None  # (attivazione, giorno)
    include_flood_trace: bool = False
    unknown: frozenset[str] = frozenset()
    max_depth: int | None = None
    observed: dict | None = field(default=None, compare=False, repr=False)

    @property
    def label(self) -> str:
        if self.replay:
            return f"replay:{self.replay[0]}:{self.replay[1]}"
        return self.snapshot_id or self.mode


def kleene_max(a, b):
    """Massimo a tre valori: None se un termine è None e l'altro è minore di 1."""
    if a is None and b is None:
        return None
    if a is None:
        return 1.0 if b >= 1 else None
    if b is None:
        return 1.0 if a >= 1 else None
    return max(a, b)


class DominoModel:
    # Valori di ripiego per i modelli costruiti nei test con __new__.
    policy = DEFAULT_POLICY
    max_depth = CONFIG["upstream"]["max_depth"]
    hv_graph = nx.Graph()
    sources = frozenset()
    aliases = {}
    energy = None
    exposure_doc = {"snapshots": {}}
    graphs = {}

    def __init__(self, data_dir: Path, policy: str | None = None, max_depth: int | None = None):
        output = data_dir / "processed" / REGION_SLUG
        self.data_dir = data_dir
        self.report = read_json(output / "ingestion_report.json")
        self.package = output / self.report["output"]["file"]
        exposure = read_json(output / "exposure.json")
        graph_data = read_json(output / "graph.json")
        source = self.report["output"]["sha256"]
        if exposure["source_sha256"] != source or graph_data["source_sha256"] != source:
            raise ValueError("Preparazione aggiornata. Rigenera esposizione e grafo per usare gli stessi dati.")
        if "policies" not in graph_data or "trace_intersections" not in next(iter(exposure["snapshots"].values()), {"trace_intersections": {}}):
            raise ValueError("Formato di esposizione o grafo precedente. Rigenera exposure e graph.")
        self.exposure_doc = exposure
        self.exposure = exposure["snapshots"]
        self.graph_data = graph_data
        self.products = {
            product["snapshot_id"]: product for product in self.report["copernicus"]["products"]
            if product["snapshot_id"] in self.exposure
        }
        self.municipalities = gpd.read_file(self.package, layer="municipalities")
        self.assets = gpd.read_file(self.package, layer="osm_assets")
        names = self.assets["name"].astype(object)
        self.assets["name"] = names.where(names.notna(), None)
        for column in ("substation_type", "cod_ac"):
            self.assets[column] = self.assets[column].astype(object).where(self.assets[column].notna(), None)
        self.records = self.assets.drop(columns=["geometry", "tags"]).set_index("asset_id").to_dict(orient="index")
        for record in self.records.values():
            record["data_issues"] = json.loads(record.get("data_issues") or "[]")
            record["aliases"] = json.loads(record.get("aliases") or "[]")
        self.aliases = {alias: asset_id for asset_id, record in self.records.items() for alias in record["aliases"]}
        self.graphs = {}
        for name, payload in graph_data["policies"].items():
            graph = nx.DiGraph(version=f"{graph_data['version']}:{name}", policy=name)
            graph.add_nodes_from(self.records)
            for edge in payload["edges"]:
                graph.add_edge(edge["cabin_id"], edge["structure_id"], **edge)
            self.graphs[name] = graph
        self.hv_graph = hv_graph_from_links(graph_data["hv_links"], [k for k, r in self.records.items() if r["category"] == "substation"])
        self.sources = frozenset(graph_data["sources"])
        self.policy = policy or graph_data.get("default_policy", DEFAULT_POLICY)
        self.max_depth = CONFIG["upstream"]["max_depth"] if max_depth is None else max_depth
        self.graph = self.graphs[self.policy]
        from .gse import EnergyResources

        self.energy = EnergyResources(data_dir)
        self._upstream_cache = {}

    def with_options(self, *, policy: str | None = None, max_depth: int | None = None) -> "DominoModel":
        """Copia leggera con un'altra politica o profondità (sensibilità)."""
        clone = copy.copy(self)
        if policy is not None:
            if policy not in self.graphs:
                raise ValueError(f"Politica sconosciuta: {policy}")
            clone.policy = policy
            clone.graph = self.graphs[policy]
        if max_depth is not None:
            clone.max_depth = max_depth
        clone._upstream_cache = {}
        return clone

    def resolve(self, asset_id: str) -> str:
        return self.aliases.get(asset_id, asset_id)

    # ---- scenari -------------------------------------------------------------------------------------------

    def scenario(self, snapshot_id: str | None, cabins: list[str] | None = None, *, replay: tuple[str, str] | None = None,
                 include_flood_trace: bool | None = None) -> Scenario:
        include = CONFIG["replay"]["include_flood_trace"] if include_flood_trace is None else include_flood_trace
        if snapshot_id is not None and snapshot_id not in self.exposure:
            raise ValueError(f"Prodotto EMS sconosciuto: {snapshot_id}")
        if replay is not None:
            observed = replay_exposure(self.exposure_doc, *replay)
        else:
            observed = self.exposure.get(snapshot_id, {})
        if cabins is not None:
            cabins = [self.resolve(cabin) for cabin in cabins]
            invalid = [cabin_id for cabin_id in cabins if self.records.get(cabin_id, {}).get("category") != "substation"]
            if invalid:
                raise ValueError(f"ID cabina non validi: {', '.join(invalid)}")
            return Scenario(snapshot_id, frozenset(cabins), "manual", None, replay, include, frozenset(), self.max_depth, observed)
        unavailable, unknown = set(), set()
        for asset_id, record in self.records.items():
            if record["category"] != "substation":
                continue
            state = direct_exposure(asset_id, observed)["state"]
            if state == "flooded_area" or (include and state == "flood_trace"):
                unavailable.add(asset_id)
            elif state == "unknown":
                unknown.add(asset_id)
        mode = "replay" if replay is not None else "historical"
        return Scenario(snapshot_id, frozenset(unavailable), mode, None, replay, include, frozenset(unknown), self.max_depth, observed)

    def asset_exposure(self, asset_id: str, scenario: Scenario) -> dict:
        if scenario.simulated_intersections is not None:
            state = "simulated_intersection" if asset_id in scenario.simulated_intersections else "outside_simulated_area"
            return {"state": state, "flood_feature_ids": [], "trace_feature_ids": [], "coverage_source_ids": []}
        observed = scenario.observed if scenario.observed is not None else self.exposure.get(scenario.snapshot_id, {})
        return direct_exposure(asset_id, observed)

    def upstream(self, scenario: Scenario) -> dict:
        depth = self.max_depth if scenario.max_depth is None else min(scenario.max_depth, self.max_depth)
        if depth < 2 or self.hv_graph.number_of_edges() == 0:
            return {}
        key = (scenario.unavailable, scenario.unknown)
        if key not in self._cache():
            eligible = [k for k, r in self.records.items() if r.get("category") == "substation" and r.get("substation_type") in ELIGIBLE]
            self._cache()[key] = upstream_states(self.hv_graph, eligible, set(self.sources), set(scenario.unavailable), set(scenario.unknown))
        return self._cache()[key]

    def _cache(self) -> dict:
        if not hasattr(self, "_upstream_cache"):
            self._upstream_cache = {}
        return self._upstream_cache

    # ---- formula ---------------------------------------------------------------------------------------------

    def direct_term(self, state: str, scenario: Scenario):
        if state in ("flooded_area", "simulated_intersection"):
            return 1.0
        if state == "flood_trace":
            return 1.0 if scenario.include_flood_trace else 0.0
        if state in ("not_detected", "outside_simulated_area"):
            return 0.0
        if scenario.mode in ("manual", "synthetic", "predictive") and scenario.snapshot_id is None and scenario.replay is None:
            return 0.0  # scenario ipotetico sulle sole cabine: l'esposizione diretta non fa parte dell'ipotesi
        return None

    def explain_chain(self, structure_id: str, scenario: Scenario) -> dict:
        structure_id = self.resolve(structure_id)
        structure = self.records.get(structure_id, {})
        if structure.get("category") not in CRITICALITY:
            raise ValueError(f"ID struttura sensibile non valido: {structure_id}")
        depth = self.max_depth if scenario.max_depth is None else min(scenario.max_depth, self.max_depth)
        upstream = self.upstream(scenario)
        isolated_value = CONFIG["upstream"]["isolated_contribution"]
        unknown_upper = CONFIG["upstream"]["unknown_upper_contribution"]
        issues = set(structure.get("data_issues") or [])
        candidates, values, uppers = [], [], []
        for _, _, edge in sorted(self.graph.in_edges(structure_id, data=True), key=lambda item: item[2]["cabin_id"]):
            cabin_id = edge["cabin_id"]
            cabin = self.records.get(cabin_id, {})
            unavailable = cabin_id in scenario.unavailable
            up = {"state": "not_evaluated"} if depth < 2 else upstream.get(cabin_id, {"state": "not_evaluated", "issue": "no_hv_connection"})
            if unavailable:
                value = upper = 1.0
                up = {"state": "not_needed"}
            elif cabin_id in scenario.unknown:
                value = upper = None
                issues.add("candidate_status_unknown")
            elif up["state"] == "isolated":
                value = upper = isolated_value
            elif up["state"] == "unknown":
                value, upper = 0.0, unknown_upper
                issues.add("upstream_status_unknown")
            else:
                value = upper = 0.0
            values.append(value)
            uppers.append(upper)
            candidates.append({
                **edge,
                "name": cabin.get("name"),
                "substation_type": cabin.get("substation_type"),
                "assumed_unavailable": unavailable,
                "direct_exposure": self.asset_exposure(cabin_id, scenario),
                "upstream_state": up["state"],
                "upstream_path": up.get("path"),
                "upstream_issue": up.get("issue"),
                "contribution": value,
                "contribution_upper": upper,
            })

        direct = self.asset_exposure(structure_id, scenario)
        e_dir = self.direct_term(direct["state"], scenario)
        if e_dir is None:
            issues.add("outside_ems_coverage")
        if not candidates:
            issues.add("no_candidates")
            e_ind = e_any = e_all = None
        else:
            if all(edge["substation_type"] == "senza_tipo" for edge in candidates):
                issues.add("candidates_untyped_only")
            if any(edge.get("method") == "proximity_fallback" for edge in candidates):
                issues.add("not_in_gse_area")
            known = [v for v in values if v is not None]
            if len(known) == len(values):
                e_ind, e_any, e_all = fmean(values), max(uppers), min(values)
            else:
                e_ind = None
                e_any = 1.0 if any(u == 1 for u in uppers if u is not None) else None
                e_all = 0.0 if any(v == 0 for v in known) else None
        if self.policy == "gse_rule_v1" and structure.get("cod_ac") is None:
            issues.add("not_in_gse_area")

        weight = CRITICALITY[structure["category"]]
        combined = kleene_max(e_dir, e_ind)
        priority = None if combined is None else round(100 * weight * combined, 2)
        # Limiti della priorità: uno sconosciuto vale 0 nel minimo e 1 nel massimo.
        lower = max(e_dir or 0.0, e_all or 0.0)
        upper = max(1.0 if e_dir is None else e_dir, 1.0 if e_any is None else e_any)
        involved = [edge for edge in candidates if edge["assumed_unavailable"]]
        isolated = [edge for edge in candidates if edge["upstream_state"] == "isolated"]
        flags = {
            "direct": e_dir == 1,
            "indirect_possible": bool(involved),
            "indirect_robust": bool(candidates) and len(involved) == len(candidates),
            "upstream_possible": not involved and bool(isolated),
            "to_verify": e_dir is None or e_ind is None or bool(issues),
        }
        return {
            "structure_id": structure_id,
            "name": structure.get("name"),
            "category": structure["category"],
            "municipality_id": structure.get("municipality_id"),
            "cod_ac": structure.get("cod_ac"),
            "aliases": structure.get("aliases", []),
            "direct_exposure": direct,
            "candidates": candidates,
            "criticality": weight,
            "E_dir": e_dir,
            "E_ind": e_ind,
            "E_ind_any": e_any,
            "E_ind_all": e_all,
            "indirect_exposure": e_ind,
            "possible_indirect_exposure": bool(involved) if candidates else None,
            "all_candidates_involved": len(involved) == len(candidates) if candidates else None,
            "flags": flags,
            "data_issues": sorted(issues),
            "priority": priority,
            "priority_upper": round(100 * weight * upper, 2),
            "priority_lower": round(100 * weight * lower, 2),
            "policy": self.policy,
            "max_depth": depth,
            "include_flood_trace": scenario.include_flood_trace,
            "snapshot_id": scenario.snapshot_id,
            "replay": list(scenario.replay) if scenario.replay else None,
            "scenario_mode": scenario.mode,
            "score_version": SCORE_VERSION,
        }

    # ---- elenchi --------------------------------------------------------------------------------------------

    def _structures(self, municipality_id: str | None):
        if municipality_id is not None and hasattr(self, "municipalities") and municipality_id not in set(self.municipalities["municipality_id"]):
            raise ValueError(f"Codice comunale sconosciuto: {municipality_id}")
        return [
            asset_id for asset_id, record in self.records.items()
            if record["category"] in CRITICALITY and municipality_id in (None, record.get("municipality_id"))
        ]

    def structures_at_risk(self, municipality_id: str | None, scenario: Scenario, limit: int | None = None) -> list[dict]:
        """Strutture con priorità nota e maggiore di zero, ordinate come il top-K (§3.7)."""
        rows = [self.explain_chain(asset_id, scenario) for asset_id in self._structures(municipality_id)]
        results = [row for row in rows if row["priority"] is not None and (
            row["priority"] > 0 or row["flags"]["direct"] or row["flags"]["indirect_possible"] or row["flags"]["upstream_possible"])]
        results.sort(key=rank_key)
        return results[:limit]

    def structures_to_verify(self, municipality_id: str | None, scenario: Scenario, scope: set[str] | None = None) -> list[dict]:
        """Strutture con priorità sconosciuta (gruppo separato, mai priorità 0)."""
        ids = [a for a in self._structures(municipality_id) if scope is None or self.records[a].get("municipality_id") in scope]
        rows = [self.explain_chain(asset_id, scenario) for asset_id in ids]
        return sorted((row for row in rows if row["priority"] is None), key=lambda row: (-row["criticality"], row["structure_id"]))

    def scenario_scope(self, scenario: Scenario) -> set[str]:
        """Comuni toccati dalla copertura o dall'allagamento dello scenario osservato."""
        observed = scenario.observed if scenario.observed is not None else self.exposure.get(scenario.snapshot_id, {})
        ids = set()
        for key in ("flood_intersections", "trace_intersections", "assessed_coverage"):
            ids.update(observed.get(key, {}))
        touched = {self.records[a]["municipality_id"] for a in ids if a in self.records}
        # Si aggiungono i comuni confinanti: chi è appena fuori copertura resta «da verificare», non scompare.
        return touched | {n for code in touched for n in self.neighbours().get(code, ())}

    def neighbours(self) -> dict[str, set[str]]:
        if getattr(self, "_neighbours", None) is None:
            frame = self.municipalities[["municipality_id", "geometry"]]
            pairs = frame.sjoin(frame, predicate="intersects")
            table = {}
            for left, right in zip(pairs["municipality_id_left"], pairs["municipality_id_right"], strict=True):
                if left != right:
                    table.setdefault(left, set()).add(right)
            self._neighbours = table
        return self._neighbours

    def simulate_outage(self, cabins: list[str], scenario_id: str | None, limit: int | None = None) -> list[dict]:
        scenario = self.scenario(scenario_id, cabins)
        return self.outage_rows(scenario, scenario.unavailable)[:limit]

    def outage_rows(self, scenario: Scenario, cabins: frozenset[str], baseline: Scenario | None = None) -> list[dict]:
        before = self.upstream(baseline) if baseline is not None else {}
        affected = set(cabins)
        affected.update(k for k, v in self.upstream(scenario).items()
                        if v["state"] == "isolated" and before.get(k, {}).get("state") != "isolated")
        structures = {structure_id for cabin in affected for structure_id in self.graph.successors(cabin)}
        results = [self.explain_chain(structure_id, scenario) for structure_id in structures]
        return sorted(results, key=rank_key)

    def cabin_priorities(self, cabins: frozenset[str]) -> list[dict]:
        results = []
        for cabin in sorted(cabins):
            edges = self.graph.out_edges(cabin, data=True)
            score = sum(CRITICALITY[self.records[target]["category"]] * edge["relative_weight"] for _, target, edge in edges)
            results.append({"cabin_id": cabin, "structures": len(edges), "check_priority": round(score, 2)})
        return sorted(results, key=lambda row: (-row["check_priority"], row["cabin_id"]))

    def sensitivity(self, structure_id: str, scenario: Scenario) -> list[dict]:
        """Priorità della struttura al variare di politica, tracce e livello (scheda, §1.2)."""
        rows = []
        for policy in self.graphs or {self.policy: None}:
            for depth in (1, 2):
                for include in (False, True):
                    variant = self.with_options(policy=policy, max_depth=depth)
                    if scenario.mode in ("historical", "replay"):
                        alt = variant.scenario(scenario.snapshot_id, replay=scenario.replay, include_flood_trace=include)
                    elif include != scenario.include_flood_trace:
                        continue
                    else:
                        alt = scenario
                    row = variant.explain_chain(structure_id, alt)
                    rows.append({"policy": policy, "max_depth": depth, "include_flood_trace": include,
                                 "priority": row["priority"], "priority_upper": row["priority_upper"],
                                 "candidates": [edge["cabin_id"] for edge in row["candidates"]]})
        return rows


def rank_key(row: dict) -> tuple:
    """Priorità decrescente, poi peso, poi dirette prima delle indirette, poi ID (§3.7)."""
    priority = row["priority"] if row["priority"] is not None else -1
    return (-priority, -row["criticality"], not row.get("flags", {}).get("direct", False), row["structure_id"])


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
