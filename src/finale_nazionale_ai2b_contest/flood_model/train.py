"""Addestramento, baseline, gate e report del modello di suscettibilità (M4).

Le soglie del gate sono quelle della guida operativa (§4, M4) e non dipendono dai risultati.
"""
import json
import platform
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import shapely
import sklearn
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..prepare import REGION_SLUG
from ..sources import source_file, write_json
from .features import FEATURES, METRIC_CRS, build_features, load_context
from .sampling import BLOCK_M, MARGIN_M, N_FOLDS, label_points, random_points, read_label_layers, spatial_folds

MODEL_VERSION = "fm1"
SEED = 20230516
GATE = {
    "min_mean_auc": 0.75,
    "min_fold_auc": 0.65,
    "min_margin_over_best_baseline": 0.03,
    "min_folds_with_margin": 4,
    "min_pr_auc_over_prevalence": 2.0,
}
BASELINES = {
    "B0a_distanza_corso_acqua": {"kind": "rule", "feature": "dist_waterway_m", "sign": -1},
    "B0b_quota_relativa": {"kind": "rule", "feature": "rel_height_m", "sign": -1},
    "B1_logistica_quota_distanza": {"kind": "logistic", "features": ["elevation_m", "dist_waterway_m"]},
    "B2_logistica_idrogeo": {"kind": "logistic", "features": ["idrogeo_p3_pct", "idrogeo_p2_pct", "idrogeo_p1_pct"]},
}
MODEL_NAME = "HGB_fm1"


def new_classifier() -> HistGradientBoostingClassifier:
    # Iperparametri fissati prima dei numeri; nessuna ricerca sui fold di test.
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
        early_stopping=False, random_state=0,
    )


class Scorer:
    """Interfaccia unica per il modello e le baseline: fit sul training, punteggio sul test."""

    def __init__(self, name: str):
        self.name = name
        self.spec = BASELINES.get(name, {"kind": "model", "features": list(FEATURES)})
        self.estimator = None
        self.calibrator = None

    @property
    def features(self) -> list[str]:
        return [self.spec["feature"]] if self.spec["kind"] == "rule" else list(self.spec["features"])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Scorer":
        kind = self.spec["kind"]
        if kind == "rule":
            # Nessun parametro per l'ordinamento; la calibrazione serve solo al Brier.
            raw = self._raw(X).reshape(-1, 1)
            self.calibrator = LogisticRegression().fit(raw, y)
        elif kind == "logistic":
            self.estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(self._impute(X[self.features]), y)
        else:
            self.estimator = new_classifier().fit(X[self.features], y)
        return self

    def _impute(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.fillna(X.median(numeric_only=True)).fillna(0)

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        values = X[self.spec["feature"]].to_numpy(dtype=float)
        values = np.where(np.isnan(values), np.nanmedian(values), values)
        return self.spec["sign"] * values

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Punteggio per l'ordinamento (AUC)."""
        if self.spec["kind"] == "rule":
            return self._raw(X)
        return self.proba(X)

    def proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.spec["kind"] == "rule":
            return self.calibrator.predict_proba(self._raw(X).reshape(-1, 1))[:, 1]
        if self.spec["kind"] == "logistic":
            return self.estimator.predict_proba(self._impute(X[self.features]))[:, 1]
        return self.estimator.predict_proba(X[self.features])[:, 1]


def build_dataset(data_dir: Path, *, samples: int, seed: int, download: bool) -> tuple[pd.DataFrame, dict, object]:
    output = data_dir / "processed" / REGION_SLUG
    report = json.loads((output / "ingestion_report.json").read_text(encoding="utf-8"))
    package = output / report["output"]["file"]
    timings = {}
    start = perf_counter()
    layers = read_label_layers(package)
    domain = layers.domain
    xy = random_points(domain, samples, seed)
    labels = label_points(xy, layers)
    timings["sampling_s"] = round(perf_counter() - start, 2)

    start = perf_counter()
    municipalities = gpd.read_file(package, layer="municipalities")
    context = load_context(data_dir, municipalities, download=download)
    timings["inputs_s"] = round(perf_counter() - start, 2)
    start = perf_counter()
    points = gpd.GeoSeries(shapely.points(xy), crs=METRIC_CRS)
    features = build_features(points, context)
    timings["features_s"] = round(perf_counter() - start, 2)

    frame = pd.concat([labels.reset_index(drop=True), features], axis=1)
    sampling = {
        "requested_points": samples,
        "seed": seed,
        "domain_km2": round(domain.area / 1e6, 1),
        "domain": "unione del layer ems_coverage (copertura valutabile al netto delle zone non analizzate)",
        "positives_flooded_area": int((frame["label"] == 1).sum()),
        "negatives_covered_not_flooded": int((frame["label"] == 0).sum()),
        "excluded_flood_trace_only": int((frame["label"] == -1).sum()),
        "missing_features": {column: int(frame[column].isna().sum()) for column in FEATURES},
        "activations": {a: {"coverage_km2": round(g.area / 1e6, 1)} for a, g in layers.coverage.items()},
        "geopackage_sha256": report["output"]["sha256"],
    }
    return frame, {"sampling": sampling, "inputs": context.sources, "timings": timings}, (context, layers, package)


def leakage_checks(frame: pd.DataFrame, fold: dict, train: np.ndarray, test: np.ndarray) -> dict:
    train_blocks = set(frame["block"].to_numpy()[train])
    test_blocks = set(fold["test_blocks"])
    train_xy = frame[["x", "y"]].to_numpy()[train]
    test_xy = frame[["x", "y"]].to_numpy()[test]
    distance, _ = cKDTree(train_xy).query(test_xy, k=1)
    return {
        "shared_blocks": len(train_blocks & test_blocks),
        "min_train_test_distance_m": round(float(distance.min()), 1),
        "margin_respected": bool(distance.min() >= MARGIN_M),
        "removed_by_margin": fold["removed_by_margin"],
        "label_in_features": any("label" in column for column in FEATURES),
        "features_from_ems": False,
    }


def evaluate(frame: pd.DataFrame, *, importance: bool = True, shuffle_control: bool = True) -> dict:
    data = frame.loc[frame["label"] >= 0].reset_index(drop=True)
    y_all = data["label"].to_numpy()
    folds = spatial_folds(data)
    names = [*BASELINES, MODEL_NAME]
    per_fold = []
    for fold in folds:
        train, test = fold["train_index"], fold["test_index"]
        X_train, X_test = data.iloc[train], data.iloc[test]
        y_train, y_test = y_all[train], y_all[test]
        prevalence = float(y_test.mean())
        record = {
            "fold": fold["fold"],
            "test_blocks": len(fold["test_blocks"]),
            "train_samples": int(len(train)),
            "test_samples": int(len(test)),
            "train_prevalence": round(float(y_train.mean()), 4),
            "test_prevalence": round(prevalence, 4),
            "leakage_checks": leakage_checks(data, fold, train, test),
            "scorers": {},
        }
        for name in names:
            start = perf_counter()
            scorer = Scorer(name).fit(X_train, y_train)
            fit_s = perf_counter() - start
            start = perf_counter()
            score = scorer.score(X_test)
            proba = scorer.proba(X_test)
            predict_s = perf_counter() - start
            single_class = len(np.unique(y_test)) < 2
            entry = {
                "roc_auc": None if single_class else round(float(roc_auc_score(y_test, score)), 4),
                "pr_auc": None if single_class else round(float(average_precision_score(y_test, score)), 4),
                "brier": round(float(brier_score_loss(y_test, proba)), 4),
                "fit_s": round(fit_s, 3),
                "predict_s": round(predict_s, 3),
            }
            if name == MODEL_NAME and importance and not single_class:
                result = permutation_importance(
                    scorer.estimator, X_test[scorer.features], y_test, scoring="roc_auc", n_repeats=5, random_state=0,
                )
                entry["permutation_importance"] = {
                    feature: round(float(value), 4) for feature, value in zip(scorer.features, result.importances_mean, strict=True)
                }
            record["scorers"][name] = entry
        if shuffle_control and len(np.unique(y_test)) == 2:
            rng = np.random.default_rng(0)
            shuffled = new_classifier().fit(X_train[list(FEATURES)], rng.permutation(y_train))
            record["leakage_checks"]["shuffled_label_auc"] = round(
                float(roc_auc_score(y_test, shuffled.predict_proba(X_test[list(FEATURES)])[:, 1])), 4,
            )
        per_fold.append(record)

    summary = {}
    for name in names:
        aucs = [f["scorers"][name]["roc_auc"] for f in per_fold]
        prs = [f["scorers"][name]["pr_auc"] for f in per_fold]
        valid = [a for a in aucs if a is not None]
        summary[name] = {
            "mean_roc_auc": round(float(np.mean(valid)), 4) if valid else None,
            "min_fold_roc_auc": round(float(np.min(valid)), 4) if valid else None,
            "mean_pr_auc": round(float(np.mean([p for p in prs if p is not None])), 4) if valid else None,
            "mean_brier": round(float(np.mean([f["scorers"][name]["brier"] for f in per_fold])), 4),
            "fit_s_total": round(sum(f["scorers"][name]["fit_s"] for f in per_fold), 2),
        }
    return {"folds": per_fold, "summary": summary, "evaluated_points": int(len(data)),
            "mean_test_prevalence": round(float(np.mean([f["test_prevalence"] for f in per_fold])), 4)}


def absolute_criteria(name: str, evaluation: dict) -> dict:
    summary = evaluation["summary"][name]
    folds = evaluation["folds"]
    pr_ratio = [
        f["scorers"][name]["pr_auc"] / f["test_prevalence"] for f in folds
        if f["scorers"][name]["pr_auc"] is not None and f["test_prevalence"] > 0
    ]
    mean_ratio = float(np.mean(pr_ratio)) if pr_ratio else 0.0
    checks = {
        "mean_auc": summary["mean_roc_auc"] is not None and summary["mean_roc_auc"] >= GATE["min_mean_auc"],
        "min_fold_auc": summary["min_fold_roc_auc"] is not None and summary["min_fold_roc_auc"] >= GATE["min_fold_auc"],
        "pr_auc_over_prevalence": mean_ratio >= GATE["min_pr_auc_over_prevalence"],
    }
    return {"checks": checks, "mean_pr_auc_over_prevalence": round(mean_ratio, 3), "passed": all(checks.values())}


def gate(evaluation: dict) -> dict:
    summary = evaluation["summary"]
    best = max(BASELINES, key=lambda name: summary[name]["mean_roc_auc"] or 0)
    margins = [
        f["scorers"][MODEL_NAME]["roc_auc"] - f["scorers"][best]["roc_auc"]
        for f in evaluation["folds"]
        if f["scorers"][MODEL_NAME]["roc_auc"] is not None and f["scorers"][best]["roc_auc"] is not None
    ]
    mean_margin = (summary[MODEL_NAME]["mean_roc_auc"] or 0) - (summary[best]["mean_roc_auc"] or 0)
    model_abs = absolute_criteria(MODEL_NAME, evaluation)
    relative = {
        "mean_margin": round(mean_margin, 4),
        "fold_margins": [round(m, 4) for m in margins],
        "folds_with_margin": sum(m >= GATE["min_margin_over_best_baseline"] for m in margins),
        "mean_margin_ok": mean_margin >= GATE["min_margin_over_best_baseline"],
    }
    relative["folds_ok"] = relative["folds_with_margin"] >= GATE["min_folds_with_margin"]
    model_passed = model_abs["passed"] and relative["mean_margin_ok"] and relative["folds_ok"]
    baseline_abs = {name: absolute_criteria(name, evaluation) for name in BASELINES}
    if model_passed:
        admitted = "model"
    elif baseline_abs[best]["passed"]:
        admitted = best
    else:
        admitted = None
    return {
        "thresholds": GATE,
        "best_baseline": best,
        "model_absolute": model_abs,
        "model_vs_best_baseline": relative,
        "model_passed": model_passed,
        "baselines_absolute": baseline_abs,
        "admitted_scorer": admitted,
        "rule": ("Il modello è ammesso se supera i criteri assoluti e la baseline migliore di almeno 0,03 di ROC-AUC "
                 "in media e in almeno 4 fold su 5. Altrimenti è ammessa la baseline migliore se supera da sola i "
                 "criteri assoluti, oppure nessun punteggio."),
    }


def cross_event(frame: pd.DataFrame) -> dict:
    """Addestra su un evento e valuta sull'altro, nelle zone non sovrapposte (informazione aggiuntiva)."""
    activations = sorted(column.removeprefix("label_") for column in frame.columns if column.startswith("label_"))
    results = {}
    for train_event in activations:
        for test_event in activations:
            if train_event == test_event:
                continue
            train = frame.loc[frame[f"label_{train_event}"] >= 0]
            test = frame.loc[(frame[f"label_{test_event}"] >= 0) & ~frame[f"in_{train_event}"]]
            y_train = train[f"label_{train_event}"].to_numpy()
            y_test = test[f"label_{test_event}"].to_numpy()
            key = f"train_{train_event}_test_{test_event}"
            if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
                results[key] = {"status": "non_valutabile", "train": int(len(train)), "test": int(len(test)),
                                "test_positives": int(y_test.sum()),
                                "reason": "una sola classe nel test: nessun allagamento osservato fuori dalla copertura dell'altro evento"}
                continue
            row = {"train": int(len(train)), "test": int(len(test)), "test_prevalence": round(float(y_test.mean()), 4)}
            for name in [*BASELINES, MODEL_NAME]:
                scorer = Scorer(name).fit(train, y_train)
                row[name] = round(float(roc_auc_score(y_test, scorer.score(test))), 4)
            results[key] = row
    return results


def fit_final(frame: pd.DataFrame, name: str) -> Scorer:
    data = frame.loc[frame["label"] >= 0]
    return Scorer(name).fit(data, data["label"].to_numpy())


def score_assets(package: Path, context, final: dict, admitted: str | None, frame: pd.DataFrame, hull) -> dict:
    """Punteggi per tutte le strutture e sottostazioni (M5), con il percentile sui punti di addestramento."""
    assets = gpd.read_file(package, layer="osm_assets", columns=["asset_id"])
    points = assets.geometry.representative_point()
    features = build_features(points, context)
    data = frame.loc[frame["label"] >= 0]
    model = final[MODEL_NAME]
    reference = np.sort(model.proba(data))
    model_scores = model.proba(features)
    admitted_scorer = final.get(admitted) if admitted not in (None, "model") else (model if admitted == "model" else None)
    admitted_scores = admitted_scorer.proba(features) if admitted_scorer is not None else None
    prevalence = float(data["label"].mean())
    threshold = None
    if admitted_scorer is not None:
        threshold = float(np.quantile(admitted_scorer.proba(data), 1 - prevalence))
    metric = points.to_crs(METRIC_CRS)
    inside = shapely.contains_xy(hull, metric.x.to_numpy(), metric.y.to_numpy())
    result = {}
    for index, asset_id in enumerate(assets["asset_id"]):
        result[asset_id] = {
            "model_score": round(float(model_scores[index]), 4),
            "model_percentile": round(100 * float(np.searchsorted(reference, model_scores[index]) / len(reference)), 1),
            "admitted_score": None if admitted_scores is None else round(float(admitted_scores[index]), 4),
            "outside_training_area": not bool(inside[index]),
            "features": {k: (None if pd.isna(v) else round(float(v), 3)) for k, v in features.iloc[index].items()},
        }
    return {
        "version": MODEL_VERSION, "admitted_scorer": admitted, "threshold": threshold,
        "threshold_rule": "quantile (1 − prevalenza di addestramento) del punteggio ammesso sui punti di addestramento, fissato prima dei numeri",
        "training_prevalence": round(prevalence, 4), "assets": result,
    }


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "machine": platform.machine(),
        "system": platform.system(),
        "processor": platform.processor(),
    }


def run(data_dir: Path, *, samples: int, seed: int = SEED, download: bool = False, spike: bool = False) -> Path:
    started = perf_counter()
    frame, meta, (context, layers, package) = build_dataset(data_dir, samples=samples, seed=seed, download=download)
    start = perf_counter()
    evaluation = evaluate(frame)
    meta["timings"]["cross_validation_s"] = round(perf_counter() - start, 2)
    decision = gate(evaluation)
    start = perf_counter()
    crossed = cross_event(frame)
    meta["timings"]["cross_event_s"] = round(perf_counter() - start, 2)

    output = data_dir / "processed" / REGION_SLUG
    report = {
        "version": MODEL_VERSION,
        "kind": "spike" if spike else "report",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task": "Classificatore di suscettibilità all'allagamento (punteggio sperimentale, non probabilità)",
        "labels": "1 = Flooded area in un prodotto EMS; 0 = copertura valutabile senza allagamento; solo Flood trace = esclusi",
        "validation": {"block_m": BLOCK_M, "folds": N_FOLDS, "splitter": "GroupKFold", "margin_m": MARGIN_M, "crs": METRIC_CRS},
        "features": list(FEATURES),
        "models": {MODEL_NAME: {"estimator": repr(new_classifier())}, **{k: v for k, v in BASELINES.items()}},
        **meta,
        "evaluation": evaluation,
        "gate": decision,
        "admitted_scorer": decision["admitted_scorer"],
        "cross_event": crossed,
        "environment": environment(),
    }
    if spike:
        report["decision_rule"] = (
            "Fissata prima dei numeri (guida §4, M0): se il modello supera la baseline migliore di almeno 0,03 di "
            "ROC-AUC media e in almeno 4 fold su 5 si prosegue come previsto; altrimenti si prosegue comunque, ma lo "
            "scenario predittivo usa la baseline migliore se supera da sola i criteri assoluti, oppure non c'è."
        )
        report["decision"] = {
            "model_beats_best_baseline": decision["model_vs_best_baseline"]["mean_margin_ok"] and decision["model_vs_best_baseline"]["folds_ok"],
            "admitted_scorer": decision["admitted_scorer"],
        }
        report["timings"]["total_s"] = round(perf_counter() - started, 2)
        target = output / "model_spike.json"
        write_json(target, report)
        return target

    # M4: modello finale su tutti i punti, salvato con le metriche.
    start = perf_counter()
    final = {name: fit_final(frame, name) for name in {MODEL_NAME, *([decision["admitted_scorer"]] if decision["admitted_scorer"] not in (None, "model") else [])}}
    meta["timings"]["final_fit_s"] = round(perf_counter() - start, 2)
    model_dir = output / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact = model_dir / "flood_model.joblib"
    domain_hull = shapely.convex_hull(shapely.multipoints(frame[["x", "y"]].to_numpy()))
    joblib.dump({
        "version": MODEL_VERSION,
        "scorers": final,
        "model_name": MODEL_NAME,
        "admitted_scorer": decision["admitted_scorer"],
        "features": list(FEATURES),
        "training_hull_wkb": shapely.to_wkb(domain_hull),
        "geopackage_sha256": meta["sampling"]["geopackage_sha256"],
    }, artifact)
    report["artifact"] = source_file(artifact, data_dir)
    start = perf_counter()
    scores = score_assets(package, context, final, decision["admitted_scorer"], frame, domain_hull)
    write_json(model_dir / "asset_scores.json", scores)
    report["asset_scores"] = {"file": "processed/emilia-romagna/model/asset_scores.json", "assets": len(scores["assets"]),
                              "outside_training_area": sum(v["outside_training_area"] for v in scores["assets"].values()),
                              "threshold": scores["threshold"], "threshold_rule": scores["threshold_rule"]}
    meta["timings"]["asset_scoring_s"] = round(perf_counter() - start, 2)
    report["timings"]["total_s"] = round(perf_counter() - started, 2)
    target = output / "model_report.json"
    write_json(target, report)
    return target
