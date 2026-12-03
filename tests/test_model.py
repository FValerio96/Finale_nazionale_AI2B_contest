import unittest

import geopandas as gpd
import networkx as nx
from shapely import STRtree
from shapely.geometry import Point, box

from finale_nazionale_ai2b_contest.copernicus import assessed_coverage
from finale_nazionale_ai2b_contest.domino import DominoModel, candidate_edges, kleene_max
from finale_nazionale_ai2b_contest.exposure import asset_matches, direct_exposure

from helpers import synthetic_model


class ExposureTest(unittest.TestCase):
    def test_not_analysed_mask_and_partial_geometry_remain_unknown(self):
        coverage = gpd.GeoDataFrame({"obj_type": ["Image Footprint", "Not Analysed"], "or_src_id": [2, 2]},
                                    geometry=[box(0, 0, 5, 5), box(2, 2, 4, 4)])
        masks = gpd.GeoDataFrame(assessed_coverage(coverage, box(0, 0, 5, 5), {2: "2023-05-21"}, "test"))
        assets = [Point(1, 1), Point(3, 3), box(4, 4, 6, 6), Point(6, 6)]
        assessed = asset_matches(STRtree(assets), list("abcd"), masks, "source_id", "covers")
        data = {"assessed_coverage": assessed, "flood_intersections": {"d": ["product:1"]}}
        self.assertEqual([direct_exposure(key, data)["state"] for key in "abcd"],
                         ["not_detected", "unknown", "unknown", "flooded_area"])

    def test_trace_has_lower_precedence_than_flooded_area(self):
        data = {"flood_intersections": {"a": ["p:1"]}, "trace_intersections": {"a": ["p:2"], "b": ["p:3"]},
                "assessed_coverage": {"a": [1], "b": [1], "c": [1]}}
        self.assertEqual([direct_exposure(key, data)["state"] for key in "abcd"],
                         ["flooded_area", "flood_trace", "not_detected", "unknown"])


class ScenarioTest(unittest.TestCase):
    def test_candidates_and_multi_cabin_scenario(self):
        assets = gpd.GeoDataFrame({"asset_id": ["a", "b", "c", "s", "isolated"],
                                    "category": ["substation"] * 3 + ["school"] * 2},
                                   geometry=[Point(x, 0) for x in [0, 500, 3000, 250, 6000]], crs=32632)
        edges = candidate_edges(assets, "proximity_v1", max_distance=1000)
        self.assertEqual([edge["cabin_id"] for edge in edges], ["a", "b"])
        model = DominoModel.__new__(DominoModel)
        model.records = {row.asset_id: {"category": row.category, "name": row.asset_id, "municipality_id": "037006"}
                         for row in assets.itertuples()}
        model.graph = nx.DiGraph()
        model.graph.add_nodes_from(model.records)
        for edge in edges:
            model.graph.add_edge(edge["cabin_id"], edge["structure_id"], **edge)
        model.exposure = {}
        scenario = model.scenario(None, ["a"])
        self.assertEqual(model.explain_chain("s", scenario)["priority"], 30)
        self.assertIsNone(model.explain_chain("isolated", scenario)["priority"])
        result = model.simulate_outage(["a", "a", "b"], None)
        self.assertEqual(len(result), 1)
        self.assertTrue(result[0]["all_candidates_involved"])
        self.assertEqual(result[0]["priority"], 60)
        with self.assertRaises(ValueError):
            model.simulate_outage(["s"], None)


class PolicyTest(unittest.TestCase):
    def setUp(self):
        # La cabina "near" è più vicina ma in un'altra area GSE; "far" è nella stessa area della scuola.
        self.assets = gpd.GeoDataFrame({
            "asset_id": ["near", "far", "secondary", "traction", "school"],
            "category": ["substation"] * 4 + ["school"],
            "substation_type": ["primaria", "primaria", "secondaria", "altro", None],
            "cod_ac": ["AC2", "AC1", "AC1", "AC1", "AC1"],
        }, geometry=[Point(100, 0), Point(3000, 0), Point(10, 0), Point(20, 0), Point(0, 0)], crs=32632)

    def test_gse_rule_excludes_closer_cabin_in_another_area(self):
        gse = candidate_edges(self.assets, "gse_rule_v1")
        proximity = candidate_edges(self.assets, "proximity_v1")
        self.assertEqual([edge["cabin_id"] for edge in gse], ["far"])
        self.assertEqual(gse[0]["method"], "gse_area_primary")
        self.assertEqual(sorted(edge["cabin_id"] for edge in proximity), ["far", "near"])
        # Secondarie e trazione non sono mai candidate dirette (A8).
        self.assertFalse({"secondary", "traction"} & {edge["cabin_id"] for edge in gse + proximity})

    def test_untyped_only_when_no_primary_and_none_otherwise(self):
        assets = self.assets.copy()
        assets.loc[assets["asset_id"] == "far", "substation_type"] = "senza_tipo"
        edges = candidate_edges(assets, "gse_rule_v1")
        self.assertEqual([(edge["cabin_id"], edge["method"]) for edge in edges], [("far", "gse_area_untyped")])
        assets = assets.loc[assets["asset_id"] != "far"]
        self.assertEqual(candidate_edges(assets, "gse_rule_v1"), [])

    def test_outside_gse_areas_falls_back_to_proximity(self):
        assets = self.assets.copy()
        assets.loc[assets["asset_id"] == "school", "cod_ac"] = None
        edges = candidate_edges(assets, "gse_rule_v1")
        self.assertEqual({edge["method"] for edge in edges}, {"proximity_fallback"})


class FormulaTest(unittest.TestCase):
    def model(self, flooded=(), covered=(), structure_state=None, **kwargs):
        records = {"k1": {"category": "substation", "substation_type": "primaria"},
                   "k2": {"category": "substation", "substation_type": "primaria"},
                   "h": {"category": "hospital"}, "s": {"category": "school"}}
        covered = set(covered) | {"h", "s"} if structure_state is None else set(covered)
        exposure = {"flood_intersections": {key: ["S:1"] for key in flooded},
                    "assessed_coverage": {key: [1] for key in covered}}
        return synthetic_model(records, [("k1", "h"), ("k2", "h"), ("k1", "s")], exposure=exposure, **kwargs)

    def test_unknown_single_candidate_gives_unknown_priority(self):
        model = self.model(covered=["k2"])  # k1 fuori copertura
        row = model.explain_chain("s", model.scenario("S"))
        self.assertIsNone(row["priority"])
        self.assertTrue(row["flags"]["to_verify"])
        self.assertIn("candidate_status_unknown", row["data_issues"])
        self.assertEqual(row["priority_lower"], 0)
        self.assertEqual(row["priority_upper"], 60)

    def test_one_unavailable_and_one_unknown(self):
        model = self.model(flooded=["k2"], covered=["k2"])
        row = model.explain_chain("h", model.scenario("S"))
        self.assertEqual(row["E_ind_any"], 1)
        self.assertIsNone(row["E_ind"])
        self.assertIsNone(row["priority"])

    def test_truth_table_of_contributions(self):
        # 1 (indisponibile) e 0 (disponibile) → media 0,5
        model = self.model(flooded=["k1"], covered=["k1", "k2"])
        row = model.explain_chain("h", model.scenario("S"))
        self.assertEqual([edge["contribution"] for edge in row["candidates"]], [1.0, 0.0])
        self.assertEqual((row["E_ind"], row["E_ind_any"], row["E_ind_all"], row["priority"]), (0.5, 1.0, 0.0, 50))
        self.assertTrue(row["flags"]["indirect_possible"])
        self.assertFalse(row["flags"]["indirect_robust"])
        # 0,5 (isolata a monte) con il livello 2
        model = self.model(flooded=["t"], covered=["k1", "k2"], hv_links=[("k2", "t")], sources=["t"], max_depth=2)
        model.records["t"] = {"category": "substation", "substation_type": "trasmissione", "data_issues": [], "aliases": []}
        model.hv_graph.add_edge("k1", "t2")
        model.records["t2"] = {"category": "substation", "substation_type": "trasmissione", "data_issues": [], "aliases": []}
        model.sources = frozenset({"t", "t2"})
        model.exposure["S"]["flood_intersections"]["t"] = ["S:2"]
        model.exposure["S"]["assessed_coverage"].update({"t": [1], "t2": [1]})
        row = model.explain_chain("h", model.scenario("S"))
        self.assertEqual({edge["cabin_id"]: edge["upstream_state"] for edge in row["candidates"]}, {"k1": "connected", "k2": "isolated"})
        self.assertEqual((row["E_ind"], row["priority"]), (0.25, 25))
        self.assertTrue(row["flags"]["upstream_possible"])
        # con max_depth = 1 il contributo vale solo 1, 0 o None
        model.max_depth = 1
        model._upstream_cache = {}
        self.assertEqual(model.explain_chain("h", model.scenario("S"))["priority"], 0)

    def test_direct_exposure_without_unavailable_candidates(self):
        model = self.model(flooded=["h"], covered=["k1", "k2", "h", "s"], structure_state="given")
        row = model.explain_chain("h", model.scenario("S"))
        self.assertEqual((row["E_dir"], row["E_ind"], row["priority"]), (1.0, 0.0, 100))
        self.assertTrue(row["flags"]["direct"])

    def test_kleene_max(self):
        self.assertEqual(kleene_max(None, 1.0), 1.0)
        self.assertIsNone(kleene_max(None, 0.5))
        self.assertIsNone(kleene_max(0.0, None))
        self.assertEqual(kleene_max(0.0, 0.5), 0.5)


if __name__ == "__main__":
    unittest.main()
