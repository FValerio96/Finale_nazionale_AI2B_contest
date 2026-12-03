import unittest

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box

from finale_nazionale_ai2b_contest.flood_model.features import FEATURES, FORBIDDEN
from finale_nazionale_ai2b_contest.flood_model.sampling import MARGIN_M, LabelLayers, label_points, spatial_folds
from finale_nazionale_ai2b_contest.flood_model.train import BASELINES, GATE, MODEL_NAME, gate


class SamplingTests(unittest.TestCase):
    def test_labels_exclude_trace_only_points(self):
        layers = LabelLayers(
            coverage={"EMSR664": box(0, 0, 100, 100)},
            flooded={"EMSR664": np.array([box(0, 0, 10, 10)])},
            traces={"EMSR664": np.array([box(20, 20, 30, 30), box(5, 5, 15, 15)])},
        )
        xy = np.array([[5, 5], [25, 25], [50, 50], [8, 8]])
        frame = label_points(xy, layers)
        self.assertEqual(list(frame["label"]), [1, -1, 0, 1])  # Flooded area vince sulla traccia

    def test_blocks_are_disjoint_and_margin_is_respected(self):
        rng = np.random.default_rng(0)
        xy = rng.uniform(0, 60_000, size=(3000, 2))
        frame = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1]})
        frame["block"] = [f"{int(x // 10_000)}_{int(y // 10_000)}" for x, y in xy]
        for fold in spatial_folds(frame):
            train_blocks = set(frame["block"].iloc[fold["train_index"]])
            self.assertFalse(train_blocks & set(fold["test_blocks"]))
            train = xy[fold["train_index"]]
            test = shapely.points(xy[fold["test_index"]])
            distance = shapely.distance(shapely.multipoints(train), test).min()
            self.assertGreaterEqual(distance, MARGIN_M)

    def test_no_label_leakage_in_features(self):
        self.assertFalse(any(word in feature for feature in FEATURES for word in FORBIDDEN))


def evaluation(model_aucs, baseline_aucs, prevalence=0.05, pr=0.2):
    names = [*BASELINES, MODEL_NAME]
    folds = []
    for i in range(5):
        scorers = {name: {"roc_auc": baseline_aucs[i], "pr_auc": pr, "brier": 0.1} for name in BASELINES}
        scorers["B0a_distanza_corso_acqua"]["roc_auc"] = 0.5
        scorers[MODEL_NAME] = {"roc_auc": model_aucs[i], "pr_auc": pr, "brier": 0.1}
        folds.append({"test_prevalence": prevalence, "scorers": scorers})
    summary = {name: {"mean_roc_auc": float(np.mean([f["scorers"][name]["roc_auc"] for f in folds])),
                      "min_fold_roc_auc": float(np.min([f["scorers"][name]["roc_auc"] for f in folds]))} for name in names}
    return {"folds": folds, "summary": summary}


class GateTests(unittest.TestCase):
    def test_thresholds_are_the_guide_ones(self):
        self.assertEqual(GATE, {"min_mean_auc": 0.75, "min_fold_auc": 0.65, "min_margin_over_best_baseline": 0.03,
                                "min_folds_with_margin": 4, "min_pr_auc_over_prevalence": 2.0})

    def test_model_admitted_only_with_margin_in_four_folds(self):
        result = gate(evaluation([0.85, 0.85, 0.85, 0.85, 0.80], [0.80] * 5))
        self.assertTrue(result["model_passed"])
        self.assertEqual(result["admitted_scorer"], "model")
        result = gate(evaluation([0.85, 0.85, 0.85, 0.81, 0.81], [0.80] * 5))
        self.assertFalse(result["model_passed"])  # 3 fold su 5
        self.assertEqual(result["admitted_scorer"], result["best_baseline"])

    def test_nothing_admitted_when_absolute_criteria_fail(self):
        result = gate(evaluation([0.70] * 5, [0.66] * 5))
        self.assertIsNone(result["admitted_scorer"])
        result = gate(evaluation([0.90] * 5, [0.80] * 5, prevalence=0.2, pr=0.3))  # PR-AUC < 2 × prevalenza
        self.assertFalse(result["model_passed"])


class PredictiveScenarioTests(unittest.TestCase):
    """T10: senza punteggio ammesso dal gate lo scenario predittivo non esiste."""

    def write_scores(self, directory, admitted):
        import json
        from pathlib import Path

        from finale_nazionale_ai2b_contest.prepare import REGION_SLUG

        target = Path(directory) / "processed" / REGION_SLUG / "model"
        target.mkdir(parents=True)
        (target / "asset_scores.json").write_text(json.dumps({
            "admitted_scorer": admitted, "threshold": 0.5, "threshold_rule": "test",
            "assets": {"C1": {"model_score": 0.9, "model_percentile": 99, "admitted_score": 0.9, "outside_training_area": False},
                       "C2": {"model_score": 0.0006, "model_percentile": 24.4, "admitted_score": 0.9, "outside_training_area": True}},
        }), encoding="utf-8")
        return Path(directory)

    def model(self, directory):
        from helpers import synthetic_model

        model = synthetic_model({"C1": {"category": "substation", "substation_type": "primaria"},
                                 "C2": {"category": "substation", "substation_type": "primaria"},
                                 "H": {"category": "hospital"}}, [("C1", "H")])
        model.data_dir = directory
        return model

    def test_no_admitted_scorer_means_no_predictive_scenario(self):
        import tempfile

        from finale_nazionale_ai2b_contest.flood_model.scoring import predictive_cabins
        from finale_nazionale_ai2b_contest.scenarios import predictive_run

        with tempfile.TemporaryDirectory() as directory:
            model = self.model(self.write_scores(directory, None))
            self.assertEqual(predictive_cabins(model.data_dir, model), ([], {"available": False}))
            with self.assertRaises(ValueError):
                predictive_run(model)

    def test_admitted_scorer_selects_only_cabins_inside_training_area(self):
        import tempfile

        from finale_nazionale_ai2b_contest.flood_model.scoring import predictive_cabins

        with tempfile.TemporaryDirectory() as directory:
            model = self.model(self.write_scores(directory, "B1_logistica_quota_distanza"))
            cabins, details = predictive_cabins(model.data_dir, model)
            self.assertEqual(cabins, ["C1"])
            self.assertTrue(details["available"])

    def test_asset_score_preserves_small_values_and_explains_the_percentile(self):
        import tempfile

        from finale_nazionale_ai2b_contest.flood_model.scoring import asset_score

        with tempfile.TemporaryDirectory() as directory:
            data_dir = self.write_scores(directory, "B1_logistica_quota_distanza")
            score = asset_score(data_dir, "C2")
        self.assertEqual(score["model_score"], 0.0006)
        self.assertTrue(score["text"].startswith("L’elemento è fuori dall’area di addestramento."))
        self.assertIn("0,0006 su una scala da 0 a 1", score["text"])
        self.assertIn("superiore al 24,4% dei punteggi dei punti di addestramento", score["text"])
