import json
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from random import Random

import geopandas as gpd
from shapely.geometry import Point, mapping

from .domino import CRITICALITY, SCORE_VERSION, DominoModel, Scenario
from .exposure import direct_exposure, replay_days

HISTORICAL_DEMO = "EMSR664-104-v1"
SCENARIO_VERSION = "scenarios-v2"
DEMO_THRESHOLDS = {"demo:cabin:A": 100, "demo:cabin:B": 150, "demo:cabin:C": 70}
DEMO_COSTS = {"demo:cabin:A": 2_000_000, "demo:cabin:B": 3_000_000, "demo:cabin:C": 1_000_000}
DEMO_NODES = {
    "demo:cabin:A": {"name": "Cabina A", "category": "substation", "x": 27, "y": 69},
    "demo:cabin:B": {"name": "Cabina B", "category": "substation", "x": 73, "y": 48},
    "demo:cabin:C": {"name": "Cabina C", "category": "substation", "x": 24, "y": 29},
    "demo:rsa:A": {"name": "RSA A", "category": "nursing_home", "x": 10, "y": 88},
    "demo:hospital:A": {"name": "Ospedale A", "category": "hospital", "x": 85, "y": 84},
    "demo:rsa:B": {"name": "RSA B", "category": "nursing_home", "x": 92, "y": 65},
    "demo:school:A": {"name": "Scuola A", "category": "school", "x": 87, "y": 25},
    "demo:school:B": {"name": "Scuola B", "category": "school", "x": 9, "y": 11},
}
DEMO_LINKS = {
    "demo:rsa:A": "demo:cabin:A",
    "demo:hospital:A": "demo:cabin:A",
    "demo:rsa:B": "demo:cabin:B",
    "demo:school:A": "demo:cabin:B",
    "demo:school:B": "demo:cabin:C",
}


@dataclass(frozen=True)
class ScenarioRun:
    scenario_id: str
    mode: str
    snapshot_id: str | None
    unavailable: frozenset[str]
    rows: tuple[dict, ...]
    inputs: dict
    to_verify: tuple[dict, ...] = ()
    scenario: Scenario | None = field(default=None, compare=False, repr=False)

    def as_dict(self) -> dict:
        return {
            "run_id": self.scenario_id,
            "mode": self.mode,
            "snapshot_id": self.snapshot_id,
            "unavailable": sorted(self.unavailable),
            "parameters": self.inputs,
        }


def model_inputs(model: DominoModel) -> dict:
    return {
        "data_sha256": model.report["output"]["sha256"],
        "graph_version": model.graph.graph["version"],
        "policy": getattr(model, "policy", None),
        "max_depth": getattr(model, "max_depth", None),
        "score_version": SCORE_VERSION,
    }


def historical_run(model: DominoModel, snapshot_id: str = HISTORICAL_DEMO, *, cabins: list[str] | None = None,
                   include_flood_trace: bool = False) -> ScenarioRun:
    scenario = model.scenario(snapshot_id, cabins, include_flood_trace=include_flood_trace)
    inputs = {
        "selection": "ems_intersections" if cabins is None else "manual",
        "include_flood_trace": include_flood_trace,
        **model_inputs(model),
    }
    to_verify = model.structures_to_verify(None, scenario, model.scenario_scope(scenario)) if cabins is None else []
    return create_run("historical", scenario, model.structures_at_risk(None, scenario), inputs, to_verify)


def replay_run(model: DominoModel, activation: str, day: str, include_flood_trace: bool = False) -> ScenarioRun:
    """Replay cumulativo: lo stato al giorno `day` usa tutti i prodotti dell'attivazione acquisiti fino a quel giorno (§3.6)."""
    days = replay_days(model.exposure_doc, activation)
    if day not in days:
        raise ValueError(f"Giorno non disponibile per {activation}: {day}. Giorni con acquisizioni: {', '.join(days)}")
    scenario = model.scenario(None, replay=(activation, day), include_flood_trace=include_flood_trace)
    inputs = {
        "selection": "cumulative_replay", "replay_id": f"replay:{activation}:{day}", "activation": activation,
        "day": day, "include_flood_trace": include_flood_trace, **model_inputs(model),
    }
    to_verify = model.structures_to_verify(None, scenario, model.scenario_scope(scenario))
    return create_run("replay", scenario, model.structures_at_risk(None, scenario), inputs, to_verify)


def hypothetical_run(
    model: DominoModel, cabins: list[str] | None = None, *, province_id: str | None = None,
    municipality_id: str | None = None, count: int | None = None, seed: int | None = None,
) -> ScenarioRun:
    inputs = {
        "selection": "seeded_sample" if count is not None else "manual",
        "province_id": province_id,
        "municipality_id": municipality_id,
        **model_inputs(model),
    }
    if count is not None:
        if cabins is not None or not isinstance(seed, int):
            raise ValueError("Per generare uno scenario servono un numero di cabine e un seme intero.")
        pool = regional_cabins(model, province_id, municipality_id)
        if not isinstance(count, int) or not 0 <= count <= len(pool):
            raise ValueError(f"Nell’area selezionata sono disponibili {len(pool)} cabine.")
        cabins = Random(seed).sample(pool, count)
        inputs.update(seed=seed, count=count, sampling="python-random-sample-sorted-ids-v1")
    scenario = model.scenario(None, cabins or [])
    return create_run("what_if", scenario, model.structures_at_risk(None, scenario), inputs)


def regional_cabins(model: DominoModel, province_id: str | None = None, municipality_id: str | None = None) -> list[str]:
    return sorted(
        asset_id for asset_id, record in model.records.items()
        if record["category"] == "substation"
        and (province_id is None or record["province_id"] == province_id)
        and (municipality_id is None or record["municipality_id"] == municipality_id)
    )


def flood_what_if_run(
    model: DominoModel, municipality_id: str, radius_km: float, *, center: tuple[float, float] | None = None,
) -> ScenarioRun:
    if not isfinite(radius_km) or not 0 < radius_km <= 50:
        raise ValueError("Il raggio dell’area simulata deve essere maggiore di zero e al massimo 50 km.")
    matches = model.municipalities.loc[model.municipalities["municipality_id"].eq(municipality_id)]
    if matches.empty:
        raise ValueError(f"Comune fuori dal perimetro regionale: {municipality_id}.")
    municipality = matches.iloc[0]
    origin = municipality.geometry.representative_point() if center is None else Point(*center)
    if not isfinite(origin.x) or not isfinite(origin.y) or not municipality.geometry.covers(origin):
        raise ValueError("Scegli un centro dell’area simulata all’interno del comune selezionato.")

    buffer = gpd.GeoSeries([origin], crs="EPSG:4326").to_crs("EPSG:32632").buffer(radius_km * 1000)
    region = model.municipalities.to_crs("EPSG:4326").geometry.union_all()
    footprint = buffer.to_crs("EPSG:4326").iloc[0].intersection(region)
    affected = model.assets.loc[model.assets.geometry.intersects(footprint), ["asset_id", "category"]]
    unavailable = frozenset(affected.loc[affected["category"].eq("substation"), "asset_id"])
    scenario = Scenario(None, unavailable, "what_if", frozenset(affected["asset_id"]))
    inputs = {
        "hazard": "flood", "selection": "hypothetical_radius", "municipality_id": municipality_id,
        "municipality_name": municipality["name"], "radius_km": radius_km, "center_lon_lat": [origin.x, origin.y],
        "footprint_geojson": mapping(footprint), **model_inputs(model),
    }
    return create_run("what_if", scenario, model.structures_at_risk(None, scenario), inputs)


def predictive_run(model: DominoModel) -> ScenarioRun:
    """Scenario predittivo (M5): cabine candidate con punteggio ammesso sopra la soglia, ipotizzate indisponibili.

    Esiste solo se il gate ha ammesso un punteggio; è sempre etichettato come simulato.
    """
    from .flood_model.scoring import predictive_cabins

    cabins, details = predictive_cabins(model.data_dir, model)
    if not details.get("available"):
        raise ValueError("Nessun punteggio ammesso dal gate: lo scenario predittivo non è disponibile.")
    scenario = Scenario(None, frozenset(cabins), "predictive")
    inputs = {"selection": "flood_susceptibility_threshold", "label": "simulato", **details,
              "evidence": "rule:flood_model_fm1", **model_inputs(model)}
    return create_run("predictive", scenario, model.structures_at_risk(None, scenario), inputs)


def rain_run(rain_mm: int = 170) -> ScenarioRun:
    if not isinstance(rain_mm, int) or not 0 <= rain_mm <= 250:
        raise ValueError("La precipitazione dimostrativa deve essere compresa fra 0 e 250 mm.")
    unavailable = frozenset(key for key, threshold in DEMO_THRESHOLDS.items() if rain_mm >= threshold)
    rows = []
    for structure_id, cabin_id in DEMO_LINKS.items():
        if cabin_id not in unavailable:
            continue
        structure = DEMO_NODES[structure_id]
        weight = CRITICALITY[structure["category"]]
        rows.append({
            "structure_id": structure_id,
            "name": structure["name"],
            "category": structure["category"],
            "municipality_id": None,
            "direct_exposure": direct_exposure(structure_id, {}),
            "candidates": [{
                "structure_id": structure_id,
                "cabin_id": cabin_id,
                "name": DEMO_NODES[cabin_id]["name"],
                "distance_m": None,
                "relative_weight": 1.0,
                "method": "synthetic_fixture",
                "verified": False,
                "assumed_unavailable": True,
                "direct_exposure": direct_exposure(cabin_id, {}),
            }],
            "criticality": weight,
            "indirect_exposure": 1.0,
            "possible_indirect_exposure": True,
            "all_candidates_involved": True,
            "priority": round(100 * weight, 2),
            "snapshot_id": None,
            "scenario_mode": "synthetic",
            "score_version": SCORE_VERSION,
        })
    inputs = {
        "rain_mm_48h": rain_mm,
        "thresholds_mm_48h": DEMO_THRESHOLDS.copy(),
        "fixture_id": "demo-rain-v1",
        "source": "hypothesis:demo-rain-v1",
        "score_version": SCORE_VERSION,
    }
    return create_run("synthetic", Scenario(None, unavailable, "synthetic"), rows, inputs)


def create_run(mode: str, scenario: Scenario, rows: list[dict], inputs: dict, to_verify: list[dict] = ()) -> ScenarioRun:
    inputs = {**inputs, "scenario_version": SCENARIO_VERSION}
    signature = json.dumps([mode, scenario.snapshot_id, sorted(scenario.unavailable), inputs], sort_keys=True)
    run_id = f"{mode}-{sha256(signature.encode()).hexdigest()[:16]}"
    return ScenarioRun(run_id, mode, scenario.snapshot_id, scenario.unavailable, tuple(rows), inputs, tuple(to_verify), scenario)
