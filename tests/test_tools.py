import json
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd

from finale_nazionale_ai2b_contest import tools
from finale_nazionale_ai2b_contest.agent import run_tool

from helpers import synthetic_model


class ToolRegistryTests(unittest.TestCase):
    def setUp(self):
        records = {"k1": {"category": "substation", "substation_type": "primaria"},
                   "h": {"category": "hospital"}, "s": {"category": "school"}}
        self.model = synthetic_model(records, [("k1", "h"), ("k1", "s")],
                                     exposure={"flood_intersections": {"k1": ["S:1"]}, "assessed_coverage": {key: [1] for key in records}})
        self.model.municipalities = gpd.GeoDataFrame({"municipality_id": ["037006"], "name": ["Test"]}, geometry=[None])
        self.scenario = self.model.scenario("S")

    def test_same_result_from_panel_and_qwen_with_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            audit = Path(directory) / "audit.jsonl"
            context = tools.ToolContext(self.model, self.scenario, audit_path=audit)
            panel = tools.call_tool("structures_at_risk", {"limit": 10}, "tools_panel", context)
            query = {"municipality_id": None, "province_id": None, "structure_id": None, "asset_ids": []}
            rows, summary = run_tool("structures_at_risk", self.model, self.scenario, query, "Quali strutture sono a rischio?", audit_path=audit)
            lines = [json.loads(line) for line in audit.read_text().splitlines()]
        self.assertEqual([row["structure_id"] for row in rows], panel["ids"])
        self.assertEqual(summary, panel["summary"])
        self.assertEqual([line["result"]["channel"] for line in lines], ["tools_panel", "qwen"])
        self.assertTrue(all(line["event"] == "tool" and "latency_ms" in line["result"] for line in lines))
        self.assertEqual(lines[0]["result"]["returned_ids"], ["h", "s"])

    def test_new_tool_appears_without_dashboard_changes(self):
        @tools.register("fake_tool", "Tool fittizio", "Solo per il test.", {"k": {"type": "int", "default": 1, "min": 1, "max": 3}})
        def fake(context, args):
            return {"summary": f"k={args['k']}", "ids": []}
        try:
            self.assertIn("fake_tool", tools.TOOLS)
            result = tools.call_tool("fake_tool", {"k": 2}, "tools_panel", tools.ToolContext(self.model, self.scenario))
            self.assertEqual(result["summary"], "k=2")
            with self.assertRaises(ValueError):
                tools.call_tool("fake_tool", {"k": 9}, "tools_panel", tools.ToolContext(self.model, self.scenario))
        finally:
            tools.TOOLS.pop("fake_tool")

    def test_validation_and_aliases(self):
        self.model.aliases = {"node/1": "h"}
        context = tools.ToolContext(self.model, self.scenario)
        result = tools.call_tool("explain_chain", {"structure_id": "node/1"}, "gui", context)
        self.assertEqual(result["ids"], ["h"])
        with self.assertRaises(ValueError):
            tools.call_tool("explain_chain", {"structure_id": "k1"}, "gui", context)
        with self.assertRaises(ValueError):
            tools.call_tool("simulate_outage", {"cabin_ids": ["h"]}, "gui", context)
