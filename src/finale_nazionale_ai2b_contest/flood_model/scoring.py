"""Uso del modello nel prodotto (M5): punteggi per elementi, sintesi, scenario predittivo.

Il punteggio non entra mai nella priorità e non modifica lo stato osservato (guida §4, M5).
"""
import json
from functools import lru_cache
from pathlib import Path

from ..prepare import REGION_SLUG

RULE_ID = "rule:flood_model_fm1"


def _output(data_dir: Path) -> Path:
    return data_dir / "processed" / REGION_SLUG


@lru_cache(maxsize=4)
def _load(path: Path, mtime: int) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return _load(path, path.stat().st_mtime_ns)


def model_report(data_dir: Path) -> dict | None:
    return load_json(_output(data_dir) / "model_report.json")


def asset_scores(data_dir: Path) -> dict | None:
    return load_json(_output(data_dir) / "model" / "asset_scores.json")


def asset_score(data_dir: Path, asset_id: str) -> dict:
    scores = asset_scores(data_dir)
    if scores is None:
        raise ValueError("Punteggi del modello non disponibili: esegui il comando flood-model.")
    entry = scores["assets"].get(asset_id)
    if entry is None:
        raise ValueError(f"Nessun punteggio per {asset_id}.")
    value = f"{entry['model_score']:.4f}".replace(".", ",")
    percentile = f"{entry['model_percentile']:.1f}".replace(".", ",")
    outside = entry["outside_training_area"]
    text = "L’elemento è fuori dall’area di addestramento. " if outside else ""
    text += (
        f"Il punteggio sperimentale {'estrapolato ' if outside else ''}è {value} su una scala da 0 a 1. "
        f"È superiore al {percentile}% dei punteggi dei punti di addestramento."
    )
    if outside:
        text += " Gli elementi fuori area sono esclusi dallo scenario predittivo."
    return {**entry, "asset_id": asset_id, "text": text, "evidence_id": RULE_ID,
            "version": scores.get("version"), "admitted_scorer": scores["admitted_scorer"], "threshold": scores.get("threshold")}


def model_summary(data_dir: Path) -> dict:
    report = model_report(data_dir)
    if report is None:
        raise ValueError("Report del modello non disponibile: esegui il comando flood-model.")
    summary = report["evaluation"]["summary"]
    gate = report["gate"]
    model = summary["HGB_fm1"]
    best = gate["best_baseline"]
    admitted = report["admitted_scorer"]
    verdict = ("ammesso" if gate["model_passed"] else "non ammesso")
    text = (f"Modello {report['version']} su {report['evaluation']['evaluated_points']} punti in 5 fold spaziali: "
            f"ROC-AUC media {model['mean_roc_auc']:.3f} (minimo {model['min_fold_roc_auc']:.3f}) contro "
            f"{summary[best]['mean_roc_auc']:.3f} della baseline migliore ({best}). Gate: modello {verdict}; "
            f"punteggio ammesso per lo scenario predittivo: {admitted or 'nessuno'}.")
    return {"text": text, "summary": summary, "gate": gate, "admitted_scorer": admitted, "version": report["version"],
            "evidence_id": RULE_ID}


def predictive_cabins(data_dir: Path, model) -> tuple[list[str], dict]:
    """Cabine candidate con punteggio ammesso sopra la soglia, solo dentro l'area di addestramento."""
    scores = asset_scores(data_dir)
    if scores is None or scores.get("admitted_scorer") is None:
        return [], {"available": False}
    threshold = scores["threshold"]
    eligible = {
        cabin for cabin, record in model.records.items()
        if record.get("category") == "substation" and record.get("substation_type") in ("primaria", "senza_tipo")
    }
    chosen = sorted(
        cabin for cabin in eligible
        if (entry := scores["assets"].get(cabin)) and not entry["outside_training_area"]
        and entry["admitted_score"] is not None and entry["admitted_score"] >= threshold
    )
    return chosen, {"available": True, "scorer": scores["admitted_scorer"], "threshold": threshold,
                    "threshold_rule": scores["threshold_rule"]}
