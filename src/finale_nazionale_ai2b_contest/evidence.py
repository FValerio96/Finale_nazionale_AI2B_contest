from functools import lru_cache
from math import isfinite
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import geopandas as gpd

from .domino import SCORE_VERSION, DominoModel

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
    add(f"rule:{SCORE_VERSION}", "calculation", "Calcolo dell’indice indiretto", {
        "formula": "100 × criticità × somma dei pesi relativi delle cabine ipotizzate indisponibili",
        "classification": "Indice di priorità simulato",
        "version": SCORE_VERSION,
        "graph_version": graph_version,
        "geopackage_sha256": None if synthetic else model.report["output"]["sha256"],
    })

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
        if snapshot in model.products:
            product = model.products[snapshot]
            add(f"ems:{snapshot}", "copernicus", f"Copernicus EMS · {product['aoi_name']}", {
                **product, "source_type": "Prodotto osservato",
            }, product.get("url"))
            exposures = [item["direct_exposure"] for item in [*structures.values(), *cabinets.values()]]
            feature_ids = {key for item in exposures for key in item["flood_feature_ids"]}
            coverage_ids = {key for item in exposures for key in item["coverage_source_ids"]}
            if feature_ids:
                features = flood_details(model.package, snapshot, model.report["output"]["sha256"])
                layer = product_member(model.package.parents[2] / product["file"], product["observed_event_format"])
                for feature_id in sorted(feature_ids):
                    add(f"ems-feature:{feature_id}", "copernicus", f"Geometria osservata · {feature_id}", {
                        "snapshot_id": snapshot, "feature_id": feature_id,
                        "source_row_index": int(feature_id.rsplit(":", 1)[1]), "source_layer": layer,
                        "archive": product["file"], "sha256": product["sha256"],
                        **features.get(feature_id, {}),
                    }, product.get("url"))
            for source in product.get("post_event_sources", []):
                source_id = source["source_id"]
                if source_id in coverage_ids:
                    add(f"ems-coverage:{snapshot}:{source_id}", "copernicus", f"Copertura EMS · {source['name']}", {
                        **source, "snapshot_id": snapshot, "source_layer": "imageFootprintA",
                        "source_key": "or_src_id", "archive": product["file"], "sha256": product["sha256"],
                    }, product.get("url"))

    for structure_id, row in structures.items():
        for edge in row.get("candidates", []):
            cabin = edge["cabin_id"]
            add(f"edge:{cabin}:{structure_id}", "hypothesis", f"Dipendenza candidata · {cabin} → {structure_id}", {
                "structure_id": structure_id, "cabin_id": cabin, "graph_version": graph_version,
                "distance_m": edge.get("distance_m"), "relative_weight": edge.get("relative_weight"),
                "method": edge.get("method"), "assumed_unavailable": edge["assumed_unavailable"],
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
