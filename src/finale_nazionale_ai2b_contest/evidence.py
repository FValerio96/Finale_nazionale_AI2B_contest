from functools import lru_cache
from math import isfinite
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import geopandas as gpd

from .domino import FORMULA, SCORE_VERSION, DominoModel

ISTAT_URL = "https://www.istat.it/notizia/confini-delle-unita-amministrative-a-fini-statistici-al-1-gennaio-2018-2/"
IDROGEO_URL = "https://idrogeo.isprambiente.it/app/page/open-data"


def build_evidence(
    model: DominoModel | None, scenario: dict, rows: list[dict], budget: dict | None = None,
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
            "rule": "BFS ottimista e pessimista verso le stazioni di trasmissione su linee ≥ 132 kV; isolata = 0,5",
            "hv_links": len(model.graph_data.get("hv_links", [])) if hasattr(model, "graph_data") else None,
            "sources": len(model.sources),
        }, "https://www.openstreetmap.org/copyright")

    structures = {row["structure_id"]: row for row in rows}
    cabinets = {edge["cabin_id"]: edge for row in rows for edge in row.get("candidates", [])}
    ids = set(structures) | set(cabinets) | set(scenario["unavailable"])
    if synthetic:
        for asset_id in sorted(ids):
            entity = structures.get(asset_id) or cabinets.get(asset_id) or {}
            add(f"hypothesis:network:{asset_id}", "hypothesis", entity.get("name") or asset_id, {
                "fixture": "Rete dimostrativa", "record_id": asset_id,
                "details": entity, "run_id": run_id,
            })
    else:
        sources = model.report["sources"]
        municipality_ids = set()
        for asset_id in sorted(ids):
            entity = model.records.get(asset_id)
            if entity is None:
                continue
            add(f"osm:{asset_id}", "osm", entity.get("name") or asset_id, {
                **sources["openstreetmap"], "snapshot_at": model.report["openstreetmap"].get("snapshot_at"),
                "record_id": asset_id, "category": entity.get("category"), "municipality_id": entity.get("municipality_id"),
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
        exposures = [item["direct_exposure"] for item in [*structures.values(), *cabinets.values()]]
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
        for code in sorted({row.get("cod_ac") for row in structures.values() if row.get("cod_ac")}):
            add(f"gse:{code}", "gse", f"Area convenzionale GSE · {code}", {
                **{k: v for k, v in model.report.get("gse_areas", {}).items() if k in ("file", "sha256", "scope", "retrieved_at")},
                "cod_ac": code, "field": "COD_AC", "attribution": "Fonte: GSE",
            }, "https://www.gse.it/servizi-per-te/autoconsumo/mappa-interattiva-delle-cabine-primarie")
        from .flood_model.scoring import RULE_ID, model_report

        report = model_report(model.data_dir) if hasattr(model, "data_dir") else None
        if report is not None:
            add(RULE_ID, "model", "Modello ML di suscettibilità (punteggio sperimentale)", {
                "version": report["version"], "admitted_scorer": report["admitted_scorer"],
                "mean_roc_auc": report["evaluation"]["summary"]["HGB_fm1"]["mean_roc_auc"],
                "best_baseline": report["gate"]["best_baseline"], "model_passed": report["gate"]["model_passed"],
                "note": "Non entra nella priorità e non modifica lo stato osservato.",
            })

    for structure_id, row in structures.items():
        for edge in row.get("candidates", []):
            cabin = edge["cabin_id"]
            add(f"edge:{cabin}:{structure_id}", "hypothesis", f"Collegamento elettrico stimato ({'area convenzionale GSE' if str(edge.get('method', '')).startswith('gse') else 'prossimità'}) · {cabin} → {structure_id}", {
                "structure_id": structure_id, "cabin_id": cabin, "graph_version": graph_version,
                "distance_m": edge.get("distance_m"), "relative_weight": edge.get("relative_weight"),
                "method": edge.get("method"), "policy": edge.get("policy"), "cod_ac": edge.get("cod_ac"),
                "assumed_unavailable": edge["assumed_unavailable"], "upstream_state": edge.get("upstream_state"),
                "contribution": edge.get("contribution"),
            })

    if budget is not None:
        parameters = {key: value for key, value in budget.items() if key not in {"interventions", "structures"}}
        add(f"budget:{run_id}", "calculation", "Ottimizzazione del budget", parameters)
        for intervention in budget.get("interventions", []):
            cabin = intervention["cabin_id"]
            add(f"budget:{run_id}:{cabin}", "budget", f"Intervento · {cabin}", intervention)
    return list(records.values())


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
