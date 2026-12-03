import unittest
from types import SimpleNamespace

import geopandas as gpd
import networkx as nx
from shapely.geometry import Point, box, shape

from finale_nazionale_ai2b_contest.budget import InterventionParameters, optimize_budget
from finale_nazionale_ai2b_contest.domino import DominoModel, Scenario
from finale_nazionale_ai2b_contest.scenarios import DEMO_COSTS, flood_what_if_run, hypothetical_run, rain_run


class ScenarioTests(unittest.TestCase):
    def test_flood_intersects_real_asset_types_and_propagates_only_from_affected_cabins(self):
        model = DominoModel.__new__(DominoModel)
        model.municipalities = gpd.GeoDataFrame(
            {"municipality_id": ["test"], "name": ["Comune"]},
            geometry=[box(11.9, 43.9, 12.1, 44.1)], crs="EPSG:4326",
        )
        assets = ["cabin-in", "cabin-out", "direct", "cascade", "unrelated"]
        categories = ["substation", "substation", "school", "school", "school"]
        model.assets = gpd.GeoDataFrame(
            {"asset_id": assets, "category": categories},
            geometry=[Point(lon, 44) for lon in (12, 12.05, 12.005, 12.02, 12.07)], crs="EPSG:4326",
        )
        model.records = {key: {"category": category, "name": key, "municipality_id": "test"}
                         for key, category in zip(assets, categories, strict=True)}
        model.exposure = {}
        model.report = {"output": {"sha256": "test"}}
        model.graph = nx.DiGraph(version="test")
        model.graph.add_nodes_from(assets)
        model.graph.add_edge("cabin-in", "cascade", cabin_id="cabin-in", relative_weight=1.0)
        model.graph.add_edge("cabin-out", "unrelated", cabin_id="cabin-out", relative_weight=1.0)

        result = flood_what_if_run(model, "test", 1, center=(12, 44))
        rows = {row["structure_id"]: row for row in result.rows}
        self.assertEqual(result.unavailable, {"cabin-in"})
        self.assertEqual(set(rows), {"direct", "cascade"})
        self.assertEqual(rows["direct"]["direct_exposure"]["state"], "simulated_intersection")
        self.assertEqual(rows["cascade"]["direct_exposure"]["state"], "outside_simulated_area")
        self.assertTrue(rows["cascade"]["possible_indirect_exposure"])
        self.assertTrue(shape(result.inputs["footprint_geojson"]).covers(Point(12.005, 44)))
        self.assertIsNone(result.snapshot_id)
        self.assertEqual(result.scenario_id, flood_what_if_run(model, "test", 1, center=(12, 44)).scenario_id)
        with self.assertRaises(ValueError):
            flood_what_if_run(model, "test", 1, center=(13, 44))

    def test_rain_presets_are_reproducible_and_budget_changes_only_indirect_exposure(self):
        self.assertEqual(len(rain_run(120).unavailable), 2)
        run = rain_run(170)
        self.assertEqual(run.scenario_id, rain_run(170).scenario_id)
        self.assertEqual(len(run.unavailable), 3)
        self.assertEqual(len(run.rows), 5)
        self.assertIsNone(run.snapshot_id)
        self.assertIsNone(run.rows[0]["municipality_id"])
        costs = {key: InterventionParameters(cost_eur=cost) for key, cost in DEMO_COSTS.items()}
        plan = optimize_budget(run.rows, 4_000_000, unavailable_cabins=run.unavailable, parameters=costs)
        self.assertEqual(plan["selected_cabin_ids"], ["demo:cabin:A", "demo:cabin:C"])
        self.assertEqual(len(plan["beneficiary_structure_ids"]), 3)
        self.assertEqual(plan["spent_eur"], 3_000_000)
        self.assertTrue(all(row["direct_exposure"]["state"] == "unknown" for row in plan["structures"]))

    def test_seeded_cabins_respect_geography_and_input_order_does_not_change_the_result(self):
        assets = {
            f"node/{n}": {"category": "substation", "province_id": "037", "municipality_id": "037006"}
            for n in range(10)
        }
        assets["outside"] = {"category": "substation", "province_id": "038", "municipality_id": "038008"}
        model = SimpleNamespace(records=assets, report={"output": {"sha256": "test"}}, graph=SimpleNamespace(graph={"version": "test"}),
                                scenario=lambda _, cabins: Scenario(None, frozenset(cabins), "manual"), structures_at_risk=lambda *_: [])
        run = hypothetical_run(model, province_id="037", count=4, seed=13)
        model.records = dict(reversed(list(assets.items())))
        repeated = hypothetical_run(model, province_id="037", count=4, seed=13)
        self.assertEqual(run.scenario_id, repeated.scenario_id)
        self.assertEqual(run.unavailable, repeated.unavailable)
        self.assertNotIn("outside", run.unavailable)
        self.assertEqual(run.inputs["seed"], 13)
        with self.assertRaises(ValueError):
            hypothetical_run(model, province_id="037", count=11, seed=13)
