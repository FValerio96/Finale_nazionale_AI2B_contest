import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd

from finale_nazionale_ai2b_contest.agent import analyze, ask, build_evidence, grounded_text, write_audit
from finale_nazionale_ai2b_contest.domino import Scenario
from finale_nazionale_ai2b_contest.evidence import describe_reference
from finale_nazionale_ai2b_contest.local_llm import generate_text, select_device

from helpers import synthetic_model


SCENARIO = {
    "run_id": "demo-170",
    "mode": "synthetic",
    "snapshot_id": None,
    "unavailable": ["demo-a", "demo-b", "demo-c"],
    "parameters": {"rain_mm_48h": 170},
}
BUDGET = {
    "budget_eur": 4_000_000,
    "spent_eur": 3_000_000,
    "remaining_eur": 1_000_000,
    "baseline_priority": 450,
    "residual_priority": 325,
    "priority_reduction": 125,
    "beneficiary_structure_ids": ["demo-s1", "demo-s2", "demo-s3"],
    "selected_cabin_ids": ["demo-a", "demo-c"],
    "interventions": [],
}


class GroundedAnswerTest(unittest.TestCase):
    def test_analysis_uses_validated_model_output_and_records_same_sources(self):
        response = {
            "text": "In sintesi, {{F02}}\nInoltre, {{F01}}\nPer il confronto, {{F04}}\n",
            "model": "Test", "model_revision": "test", "input_tokens": 25, "output_tokens": 12,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "nested" / "audit.jsonl"
            with patch("finale_nazionale_ai2b_contest.agent.generate_text", return_value=response):
                result = analyze(None, SCENARIO, [], BUDGET, audit_path=path)
            logged = json.loads(path.read_text())
        self.assertTrue(result["generative"])
        self.assertEqual(result["status"], "generated")
        self.assertIn("3.000.000 €", result["answer"])
        self.assertIn("In sintesi, il piano", result["answer"])
        self.assertEqual(logged["evidence"], result["evidence"])
        self.assertEqual(logged["result"]["citations"], result["citations"])
        self.assertEqual(logged["scenario"]["parameters"]["rain_mm_48h"], 170)

    def test_invented_fact_or_missing_required_fact_does_not_reach_user(self):
        for raw in ("{{F99}}\n", "{{F01}}\nRaccomando 5.000.000 €", "{{F01}}\n"):
            with self.subTest(raw=raw):
                with patch("finale_nazionale_ai2b_contest.agent.generate_text", return_value={"text": raw}):
                    result = analyze(None, SCENARIO, [], BUDGET)
                self.assertEqual(result["status"], "generation_rejected")
                self.assertFalse(result["generative"])
                self.assertNotIn("5.000.000", result["answer"])
                self.assertIn("3.000.000 €", result["answer"])

    def test_synthetic_evidence_stays_separate_from_real_sources(self):
        records = build_evidence(None, SCENARIO, [], BUDGET)
        self.assertEqual({row["kind"] for row in records}, {"hypothesis", "calculation"})
        self.assertTrue(all(record["url"] is None for record in records))
        with self.assertRaises(ValueError):
            grounded_text("Inoltre, {{F01}}\n{{F01}}", [{"fact_id": "F01", "text": "Fatto.", "evidence_ids": []}])

    def test_pipeline_events_use_versioned_source_bundle(self):
        evidence = build_evidence(None, SCENARIO, [], BUDGET)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "audit.jsonl"
            write_audit(path, "scenario", scenario=SCENARIO, evidence=evidence, payload={"count": 3})
            write_audit(path, "budget", scenario=SCENARIO, evidence=evidence, payload=BUDGET)
            records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([entry["event"] for entry in records], ["scenario", "budget"])
        self.assertEqual(records[0]["evidence"], records[1]["evidence"])
        self.assertEqual(records[1]["result"]["budget_eur"], 4_000_000)


class GroundedChatTest(unittest.TestCase):
    def setUp(self):
        self.model = synthetic_model({
            "node/1": {"category": "substation", "substation_type": "trasmissione", "name": "Stazione Nord"},
            "node/2": {"category": "substation", "substation_type": "primaria", "name": "Cabina Centro"},
            "node/3": {"category": "hospital", "name": "Ospedale Maggiore"},
        }, [("node/2", "node/3")], hv_links=[("node/1", "node/2")], sources=["node/1"], max_depth=2)
        self.model.hv_graph.edges["node/1", "node/2"]["line_ids"] = ["way/50"]
        self.model.report = {"output": {"sha256": "test"}, "sources": {"openstreetmap": {}, "istat": {}}, "openstreetmap": {}}
        self.model.products = {}
        self.model.municipalities = gpd.GeoDataFrame({
            "municipality_id": ["037006"], "name": ["Bologna"], "idrogeo_available": [False],
        }, geometry=[None])
        self.active = Scenario(None, frozenset({"node/2"}), "what_if", frozenset())

    def test_structure_question_grounds_priority_without_using_active_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "audit.jsonl"
            result = ask("Perché l’Ospedale Maggiore ha questa priorità?", self.model, self.active,
                         budget_eur=3_000_000, audit_path=path, generate=False)
            tool, answer = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(result["tool"], "explain_chain")
        self.assertIn("100 punti", result["answer"])
        self.assertIn("Cabina Centro (node/2) → Ospedale Maggiore (node/3)", result["answer"])
        self.assertIn("all’esposizione indiretta della struttura è 1 su 1", result["answer"])
        self.assertNotIn("max(E_dir", result["answer"])
        self.assertNotIn("budget", result["answer"].lower())
        self.assertEqual(tool["result"]["query_id"], result["query_id"])
        self.assertEqual(answer["result"]["tool_event_id"], tool["event_id"])
        self.assertEqual(answer["evidence"], result["evidence"])
        by_id = {source["evidence_id"]: source for source in result["evidence"]}
        self.assertEqual(by_id["edge:node/2:node/3"]["details"]["contribution"], 1)
        where, meaning = describe_reference(by_id["edge:node/2:node/3"])
        self.assertIn("graph.json", where)
        self.assertIn("Contributo", meaning)
        self.assertEqual(set(by_id), {ref for row in result["citations"] for ref in row["evidence_ids"]})

    def test_outage_cascade_preserves_scenario_and_cites_upstream_cut(self):
        base = Scenario(None, frozenset(), "what_if", frozenset({"node/1"}))
        question = "Se crolla la cabina Stazione Nord cosa succede a cascata?"
        result = ask(question, self.model, base, generate=False)
        self.assertEqual(result["tool"], "simulate_outage")
        self.assertIn("50 punti", result["answer"])
        self.assertIn("isolata a monte", result["answer"])
        self.assertIn("all’esposizione indiretta della struttura è 0,5 su 1", result["answer"])
        self.assertIn("a monte", result["answer"])
        self.assertIn("Stazione Nord (node/1)", result["answer"])
        self.assertIn("priorità era 0 punti", result["answer"])
        self.assertIn("osm:way/50", [source["evidence_id"] for source in result["evidence"]])
        self.assertEqual(base.unavailable, frozenset())

    def test_budget_question_explains_which_structure_benefits(self):
        result = ask("Perché sono state scelte alcune strutture e non altre?", self.model, self.active,
                     parameters={"node/2": {"cost_eur": 150_000, "effectiveness": .5}},
                     budget_eur=200_000, max_interventions=1, generate=False)
        self.assertEqual(result["tool"], "optimize_budget")
        self.assertIn("150.000 €", result["answer"])
        self.assertIn("Ospedale Maggiore", result["answer"])
        self.assertIn("100 → 50 punti", result["answer"])
        intervention = next(item for item in result["evidence"] if item["kind"] == "budget")
        self.assertEqual(intervention["details"]["beneficiary_terms"][0]["reduction_points"], 50)

    def test_cabin_impact_ranking_has_no_spending_arguments(self):
        result = ask("Top 3 cabine per impatto", self.model, self.active, generate=False)
        self.assertEqual(result["tool"], "top_k_substations")
        self.assertEqual(result["arguments"], {"method": "impact", "k": 3})
        self.assertTrue(result["citations"])

    def test_auto_device_prefers_cuda_and_explicit_device_requires_it(self):
        from types import SimpleNamespace

        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True),
                                backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
        self.assertEqual(select_device(torch, "auto"), "cuda")
        self.assertEqual(select_device(torch, "cpu"), "cpu")
        torch.cuda.is_available = lambda: False
        self.assertEqual(select_device(torch, "auto"), "cpu")
        with self.assertRaises(RuntimeError):
            select_device(torch, "cuda")

    def test_auto_device_retries_cuda_memory_failure_on_cpu(self):
        import torch

        with (
            patch.dict("os.environ", {"DOMINO_LLM_DEVICE": "auto"}),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "empty_cache"),
            patch("finale_nazionale_ai2b_contest.local_llm._generate",
                  side_effect=[torch.OutOfMemoryError("CUDA"), {"device": "cpu"}]) as inference,
        ):
            result = generate_text("Perché?", [{"fact_id": "F01", "text": "Fatto."}])
        self.assertEqual([call.args[3] for call in inference.call_args_list], ["cuda", "cpu"])
        self.assertEqual(result["device_fallback"], "cuda_out_of_memory")
