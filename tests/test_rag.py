import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from finale_nazionale_ai2b_contest.agent import analyze, build_evidence, grounded_text, write_audit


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
    def test_highest_priority_answer_requires_the_graph_reason(self):
        highest = {
            "structure_id": "way/100", "name": "Ospedale", "category": "hospital",
            "criticality": 1.0, "priority": 75.0, "E_ind": 0.75,
            "direct_exposure": {"state": "not_detected"},
            "candidates": [{"cabin_id": "way/200", "name": "Cabina Nord", "assumed_unavailable": True}],
        }
        lower = {**highest, "structure_id": "way/101", "name": "Altra struttura", "priority": 20.0}
        question = "Dimmi qual è la struttura più a rischio e perché"
        with patch("finale_nazionale_ai2b_contest.agent.generate_text", return_value={"text": "{{F01}}\n{{F02}}"}):
            result = analyze(None, SCENARIO, [lower, highest], None, question=question)
        self.assertEqual(result["status"], "generation_rejected")
        self.assertIn("Ospedale è prima", result["answer"])
        self.assertIn("Cabina Nord (ipotizzata indisponibile)", result["answer"])
        self.assertIn("edge:way/200:way/100", result["citations"][-1]["evidence_ids"])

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
