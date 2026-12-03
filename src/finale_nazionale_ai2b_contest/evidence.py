from functools import lru_cache
from math import isfinite
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import geopandas as gpd
import networkx as nx

from .domino import CONFIG, FORMULA, SCORE_VERSION, DominoModel, Scenario

ISTAT_URL = "https://www.istat.it/notizia/confini-delle-unita-amministrative-a-fini-statistici-al-1-gennaio-2018-2/"
IDROGEO_URL = "https://idrogeo.isprambiente.it/app/page/open-data"


def build_evidence(
    model: DominoModel | None, scenario: dict, rows: list[dict], budget: dict | None = None,
    *, asset_ids=(), municipality_ids=(), area_codes=(), include_unavailable=True, include_model=True,
) -> list[dict]:
    records = {}

    def add(evidence_id: str, kind: str, label: str, details: dict, url: str | None = None) -> None:
        if evidence_id not in records:
            records[evidence_id] = {
                "evidence_id": evidence_id, "kind": kind, "label": label, "details": details, "url": url,
            }

    run_id = scenario["run_id"]
    synthetic = scenario["mode"] == "synthetic"
    if model is None and not synthetic:
        raise ValueError("Il catalogo regionale è richiesto per questo scenario.")
    add(f"hypothesis:{run_id}", "hypothesis", "Parametri dello scenario", scenario)
    graph_version = "synthetic-v1" if synthetic else model.graph.graph.get("version")
    add(f"rule:{SCORE_VERSION}", "calculation", "Calcolo della priorità", {
        "formula": FORMULA,
        "classification": "Indice di priorità simulato, logica a tre valori: sconosciuto ≠ 0",
        "version": SCORE_VERSION,
        "graph_version": graph_version,
        "geopackage_sha256": None if synthetic else model.report["output"]["sha256"],
    })
    policy = getattr(model, "policy", None) if model is not None else None
    if policy:
        add(f"rule:{policy}", "calculation", f"Collegamento elettrico stimato · {policy}", {
            "policy": policy,
            "rule": ("primarie nella stessa area convenzionale GSE; se assenti, sottostazioni senza tipo; altrimenti nessuna"
                     if policy == "gse_rule_v1" else "fino a 3 primarie o senza tipo entro 5 km"),
            "verified": False,
        })
    if model is not None and not synthetic and getattr(model, "max_depth", 1) >= 2:
        add("rule:upstream_isolation_v1", "calculation", "Possibile dipendenza a monte (rete AT ricostruita da OSM)", {
            "rule": "Raggiungibilità delle stazioni di trasmissione nella rete AT, escludendo i nodi indisponibili",
            "settings": CONFIG["upstream"],
            "hv_links": len(model.graph_data.get("hv_links", [])) if hasattr(model, "graph_data") else None,
            "sources": len(model.sources),
        }, "https://www.openstreetmap.org/copyright")

    structures = {row["structure_id"]: row for row in rows}
    cabinets = [edge for row in rows for edge in row.get("candidates", [])]
    ids = set(structures) | {edge["cabin_id"] for edge in cabinets} | set(asset_ids)
    if include_unavailable:
        ids.update(scenario["unavailable"])
    if synthetic:
        for asset_id in sorted(ids):
            entity = structures.get(asset_id) or next((e for e in cabinets if e["cabin_id"] == asset_id), {})
            add(f"hypothesis:network:{asset_id}", "hypothesis", entity.get("name") or asset_id, {
                "fixture": "Rete dimostrativa", "record_id": asset_id,
                "details": entity, "run_id": run_id,
            })
    else:
        sources = model.report["sources"]
        municipality_ids = set(municipality_ids)
        for asset_id in sorted(ids):
            entity = model.records.get(asset_id)
            if entity is None:
                continue
            add(f"osm:{asset_id}", "osm", entity.get("name") or asset_id, {
                **sources["openstreetmap"], "snapshot_at": model.report["openstreetmap"].get("snapshot_at"),
                "record_id": asset_id, "source_layer": "osm_assets", "category": entity.get("category"),
                "municipality_id": entity.get("municipality_id"), "aliases": entity.get("aliases", []),
            }, f"https://www.openstreetmap.org/{asset_id}")
            municipality_ids.add(entity["municipality_id"])

        municipalities = model.municipalities.loc[model.municipalities["municipality_id"].isin(municipality_ids)]
        for row in municipalities.itertuples(index=False):
            code = row.municipality_id
            add(f"istat:{code}", "istat", f"ISTAT · {row.name}", {
                **sources["istat"], "layer": "Com01012024_g_WGS84", "field": "PRO_COM_T", "record_id": code,
            }, ISTAT_URL)
            if row.idrogeo_available:
                add(f"idrogeo:{code}", "idrogeo", f"IdroGEO · {row.name}", {
                    **sources["idrogeo"], "record_key": "pro_com", "record_id": str(int(code)),
                    "municipality_id": code, "field": "aridp3_p", "unit": "%",
                    "value": finite_value(row.aridp3_p),
                    "meaning": "Superficie comunale a pericolosità idraulica elevata P3",
                }, IDROGEO_URL)

        snapshot = scenario.get("snapshot_id")
        exposures = [item["direct_exposure"] for item in [*structures.values(), *cabinets]]
        feature_ids = {key for item in exposures for key in [*item["flood_feature_ids"], *item.get("trace_feature_ids", [])]}
        coverage = set()
        for item in exposures:
            for key in item["coverage_source_ids"]:
                if isinstance(key, str) and ":" in key:
                    snap, source_id = key.rsplit(":", 1)
                    coverage.add((snap, int(source_id)))
                elif snapshot is not None:
                    coverage.add((snapshot, int(key)))
        catalog = model.exposure_doc.get("features", {}) if hasattr(model, "exposure_doc") else {}
        snapshots = {snapshot} if snapshot in model.products else set()
        snapshots |= {catalog[key]["snapshot_id"] for key in feature_ids if key in catalog}
        snapshots |= {snap for snap, _ in coverage}
        params = scenario["parameters"]
        if params.get("replay_id"):
            from .exposure import replay_products

            snapshots.update(replay_products(model.exposure_doc, params["activation"], params["day"]))
        for snap in sorted(s for s in snapshots if s in model.products):
            product = model.products[snap]
            add(f"ems:{snap}", "copernicus", f"Copernicus EMS · {product['aoi_name']} · {snap}", {
                **product, "source_type": "Prodotto osservato",
            }, product.get("url"))
            own = sorted(key for key in feature_ids if key.startswith(snap + ":"))
            if own:
                features = flood_details(model.package, snap, model.report["output"]["sha256"])
                layer = product_member(model.package.parents[2] / product["file"], product["observed_event_format"])
                for feature_id in own:
                    add(f"ems-feature:{feature_id}", "copernicus", f"Geometria osservata · {feature_id}", {
                        "snapshot_id": snap, "feature_id": feature_id,
                        "source_row_index": int(feature_id.rsplit(":", 1)[1]), "source_layer": layer,
                        "archive": product["file"], "sha256": product["sha256"],
                        **features.get(feature_id, {}), **catalog.get(feature_id, {}),
                    }, product.get("url"))
            for source in product.get("post_event_sources", []):
                source_id = source["source_id"]
                if (snap, source_id) in coverage:
                    add(f"ems-coverage:{snap}:{source_id}", "copernicus", f"Copertura EMS · {source['name']}", {
                        **source, "snapshot_id": snap, "source_layer": "imageFootprintA",
                        "source_key": "or_src_id", "archive": product["file"], "sha256": product["sha256"],
                    }, product.get("url"))
        if scenario.get("parameters", {}).get("replay_id"):
            params = scenario["parameters"]
            add(params["replay_id"], "calculation", f"Replay cumulativo · {params['activation']} · {params['day']}", {
                "rule": "unione dei prodotti acquisiti fino alla fine del giorno; precedenza flooded_area > flood_trace > not_detected > unknown",
                "include_flood_trace": params["include_flood_trace"], "products": sorted(snapshots),
            })
        codes = set(area_codes) | {row["cod_ac"] for row in structures.values() if row.get("cod_ac")}
        for code in sorted(codes):
            add(f"gse:{code}", "gse", f"Area convenzionale GSE · {code}", {
                **{k: v for k, v in model.report.get("gse_areas", {}).items() if k in ("file", "sha256", "scope", "retrieved_at")},
                "cod_ac": code, "field": "COD_AC", "attribution": "Fonte: GSE",
            }, "https://www.gse.it/servizi-per-te/autoconsumo/mappa-interattiva-delle-cabine-primarie")
        from .flood_model.scoring import RULE_ID, model_report

        report = model_report(model.data_dir) if include_model and hasattr(model, "data_dir") else None
        if report is not None:
            add(RULE_ID, "model", "Modello ML di suscettibilità (punteggio sperimentale)", {
                "version": report["version"], "admitted_scorer": report["admitted_scorer"],
                "mean_roc_auc": report["evaluation"]["summary"]["HGB_fm1"]["mean_roc_auc"],
                "best_baseline": report["gate"]["best_baseline"], "model_passed": report["gate"]["model_passed"],
                "note": "Non entra nella priorità e non modifica lo stato osservato.",
            })

    for structure_id, row in structures.items():
        if "E_dir" in row:
            add(f"score:{run_id}:{structure_id}", "calculation", f"Termini della priorità · {structure_id}", {
                key: value for key, value in row.items() if key != "candidates"
            })
        for edge in row.get("candidates", []):
            cabin = edge["cabin_id"]
            add(f"edge:{cabin}:{structure_id}", "hypothesis", f"Collegamento elettrico stimato ({'area convenzionale GSE' if str(edge.get('method', '')).startswith('gse') else 'prossimità'}) · {cabin} → {structure_id}", {
                "structure_id": structure_id, "cabin_id": cabin, "graph_version": graph_version,
                "distance_m": edge.get("distance_m"), "relative_weight": edge.get("relative_weight"),
                "method": edge.get("method"), "policy": edge.get("policy"), "cod_ac": edge.get("cod_ac"),
                "assumed_unavailable": edge["assumed_unavailable"], "upstream_state": edge.get("upstream_state"),
                "contribution": edge.get("contribution"), "contribution_upper": edge.get("contribution_upper"),
                "direct_exposure": edge.get("direct_exposure"), "upstream_path": edge.get("upstream_path"),
                "upstream_issue": edge.get("upstream_issue"),
            })

    if budget is not None:
        parameters = {key: value for key, value in budget.items() if key not in {"interventions", "structures"}}
        add(f"budget:{run_id}", "calculation", "Ottimizzazione del budget", parameters)
        for intervention in budget.get("interventions", []):
            cabin = intervention["cabin_id"]
            add(f"budget:{run_id}:{cabin}", "budget", f"Intervento · {cabin}", intervention)
    return list(records.values())


def upstream_evidence(model: DominoModel, scenario: Scenario, edge: dict, query_id: str) -> list[dict]:
    """Conserva i tratti OSM del percorso o il taglio che isola la cabina dalle sorgenti AT."""
    state, cabin = edge["upstream_state"], edge["cabin_id"]
    path = edge.get("upstream_path") or []
    graph = model.hv_graph
    lines = list(zip(path, path[1:]))
    boundary = []
    component = []
    if state == "isolated":
        remaining = nx.subgraph_view(graph, filter_node=lambda node: node not in scenario.unavailable)
        reached = nx.node_connected_component(remaining, cabin)
        component = sorted(reached)
        lines = list(remaining.subgraph(reached).edges)
        boundary = sorted((a, b) for a in reached for b in graph[a] if b in scenario.unavailable)
        lines.extend(boundary)
    if not lines:
        return []
    source = model.report["sources"]["openstreetmap"]
    line_ids = sorted({line_id for a, b in lines for line_id in graph[a][b].get("line_ids", [])})
    node_ids = set(path) | {b for _, b in boundary}
    proof = {
        "state": state, "cabin_id": cabin, "path": path, "reachable_component": component,
        "excluded_boundary": boundary, "source_station_ids": sorted(model.sources),
        "lines": [{"a": a, "b": b, **graph[a][b]} for a, b in lines],
        "rule_id": "rule:upstream_isolation_v1",
    }
    return [{
        "evidence_id": f"upstream:{query_id}:{cabin}", "kind": "calculation", "url": None,
        "label": f"Raggiungibilità sulla rete AT · {cabin}", "details": proof,
    }, *[
        {"evidence_id": f"osm:{line_id}", "kind": "osm", "label": f"Tratto AT OSM · {line_id}",
         "url": f"https://www.openstreetmap.org/{line_id}",
         "details": {**source, "record_id": line_id, "source_layer": "power_lines"}}
        for line_id in line_ids
    ], *[
        {"evidence_id": f"osm:{node_id}", "kind": "osm", "label": model.records[node_id].get("name") or node_id,
         "url": f"https://www.openstreetmap.org/{node_id}",
         "details": {**source, "record_id": node_id, "source_layer": "osm_assets",
                     "category": model.records[node_id]["category"]}}
        for node_id in sorted(node_ids) if node_id != cabin and node_id in model.records
    ]]


def finite_value(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


@lru_cache(maxsize=24)
def flood_details(package: Path, snapshot: str, data_sha256: str) -> dict:
    condition = "snapshot_id = '" + snapshot.replace("'", "''") + "'"
    table = gpd.read_file(
        package, layer="ems_floods", where=condition, ignore_geometry=True,
        columns=["feature_id", "notation", "dmg_src_id", "acquisition_at"],
    )
    table = table.set_index("feature_id").astype(object)
    return table.where(table.notna(), None).to_dict("index")


@lru_cache(maxsize=24)
def product_member(path: Path, observed_format: str) -> str:
    extension = ".json" if observed_format == "geojson" else ".shp"
    try:
        with ZipFile(path) as archive:
            return next(name for name in archive.namelist() if "_observedEventA_" in name and name.endswith(extension))
    except (OSError, BadZipFile, StopIteration):
        return f"observedEventA{extension}"


def describe_reference(record: dict) -> tuple[str, str]:
    """Indica dove cercare un dato e come leggerlo, a partire dal riferimento in audit."""
    ref, kind, details = record["evidence_id"], record["kind"], record["details"]
    base = "data/processed/emilia-romagna"
    archive = details.get("archive") or details.get("file") or ""
    audit = f"{base}/audit.jsonl · {ref}"
    gpkg = f"{base}/emilia_romagna.gpkg"
    if kind == "osm":
        layer = details.get("source_layer", "osm_assets")
        return f"{gpkg} · {layer} · {details['record_id']}", (
            "Geometria del tratto usato nella rete AT ricostruita." if layer == "power_lines"
            else "Elemento dell’inventario OpenStreetMap usato come nodo del grafo."
        )
    if kind == "istat":
        return f"{gpkg} · municipalities · {details['field']} {details['record_id']}", "Codice e confine del comune usato nel filtro."
    if kind == "idrogeo":
        return f"data/{archive} · pro_com {details['record_id']} · {details['field']}", (
            f"{details['meaning']} · {details['value']} {details['unit']}" if details["value"] is not None else details["meaning"]
        )
    if ref.startswith("ems-feature:"):
        return f"data/{archive} · {details.get('source_layer')} · riga {details['source_row_index']}", (
            f"Geometria EMS {details['feature_id']} · {details.get('class') or 'allagamento osservato'}"
            f" · {(details.get('acquisition_at') or '')[:10]}".rstrip(" ·")
        )
    if ref.startswith("ems-coverage:"):
        return f"data/{archive} · {details['source_layer']} · or_src_id {details['source_id']}", (
            f"Impronta dell’immagine acquisita il {(details.get('acquisition_at') or 'giorno sconosciuto')[:10]}."
        )
    if ref.startswith("ems:"):
        return f"data/{archive} · {details['snapshot_id']}", f"Prodotto Copernicus EMS per l’area {details['aoi_name']}."
    if ref.startswith("replay:"):
        return f"{base}/exposure.json · {ref.removeprefix('replay:')}", (
            f"Prodotti cumulati fino al giorno del replay ({len(details['products'])})."
        )
    if ref.startswith("edge:"):
        return f"{base}/graph.json · {details.get('policy')} · {details['cabin_id']} → {details['structure_id']}", (
            f"Cabina candidata della struttura. Contributo a E_ind nello scenario: "
            f"{details['contribution'] if details['contribution'] is not None else 'sconosciuto'}."
        )
    if ref.startswith("upstream:"):
        return audit, f"Verifica del percorso AT per {details['cabin_id']} su {len(details['lines'])} collegamenti tra nodi OSM."
    if ref.startswith("outage-effect:"):
        return audit, f"Termini della priorità di {details['simulated']['structure_id']} prima e dopo il fuori servizio simulato."
    if ref.startswith("score:"):
        score = details["priority"]
        return audit, (f"Priorità {'sconosciuta' if score is None else str(score) + ' punti'} per {details['structure_id']} "
                       f"con peso {details['criticality']}, E_dir {details['E_dir']} ed E_ind {details['E_ind']}.")
    if ref.startswith("gse:"):
        return f"{gpkg} · gse_areas · COD_AC {details['cod_ac']}", "Area convenzionale GSE usata per collegare gli elementi."
    if ref.startswith("cer"):
        location = f"data/{archive}" if archive else "Elenco CER GSE"
        return f"{location} · Area_Convenzionale {details['cod_ac']} · {ref}", (
            "Riga dell’elenco delle comunità energetiche." if ref.startswith("cer:") else "Ricerca delle CER nella stessa area convenzionale."
        )
    if ref.startswith("budget:"):
        if kind == "budget":
            return audit, f"Stima per {details['cabin_id']}. Fonte del costo: {details['cost_source']}."
        return audit, f"Vincoli e risultato dell’ottimizzazione, versione {details['method_version']}."
    if ref.startswith("hypothesis:"):
        params = details.get("parameters", {})
        meaning = "Impostazioni dello scenario usato per il calcolo."
        if params.get("hazard") == "flood":
            meaning = f"Perimetro alluvionale simulato a {params['municipality_name']}, raggio {params['radius_km']:g} km."
        if params.get("simulated_cabin_ids"):
            meaning += " La simulazione imposta come indisponibili le cabine indicate nella domanda."
        return audit, meaning
    if kind == "model":
        where = f"{base}/{archive or 'model_report.json'} · {details.get('record_key') or 'valutazione'}"
        if "asset_id" in details:
            value = f"{details['model_score']:.4f}".replace(".", ",")
            return where, f"Punteggio sperimentale {value}." + (" Estrapolazione fuori area." if details["outside_training_area"] else "")
        return where, "Metriche di validazione e decisione del gate."
    if ref.startswith("tool:"):
        return audit, f"Argomenti e ID restituiti dal tool {details['tool']}."
    if ref.startswith("ranking:"):
        return audit, "Regola di ordinamento, risultati ed eventuali ex aequo."
    if ref.startswith("rule:"):
        entry = "domino.py · FORMULA e config/scoring.toml" if ref == f"rule:{SCORE_VERSION}" else (
            "power_lines.py · upstream_states e config/scoring.toml" if ref == "rule:upstream_isolation_v1"
            else "domino.py · candidate_edges e config/scoring.toml"
        )
        return f"{entry} · {ref.removeprefix('rule:')}", details.get("formula") or details.get("rule", "Regola di calcolo.")
    return audit, record["label"]
