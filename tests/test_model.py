import unittest

import geopandas as gpd
import networkx as nx
from shapely import STRtree
from shapely.geometry import Point, box

from finale_nazionale_ai2b_contest.copernicus import assessed_coverage
from finale_nazionale_ai2b_contest.domino import DominoModel, candidate_edges
from finale_nazionale_ai2b_contest.exposure import asset_matches, direct_exposure


class ExposureTest(unittest.TestCase):
    def test_not_analysed_mask_and_partial_geometry_remain_unknown(self):
        coverage = gpd.GeoDataFrame({"obj_type": ["Image Footprint", "Not Analysed"], "or_src_id": [2, 2]},
                                    geometry=[box(0, 0, 5, 5), box(2, 2, 4, 4)])
        masks = gpd.GeoDataFrame(assessed_coverage(coverage, box(0, 0, 5, 5), {2: "2023-05-21"}, "test"))
        assets = [Point(1, 1), Point(3, 3), box(4, 4, 6, 6), Point(6, 6)]
        assessed = asset_matches(STRtree(assets), list("abcd"), masks, "source_id", "covers")
        data = {"assessed_coverage": assessed, "flood_intersections": {"d": ["product:1"]}}
        self.assertEqual([direct_exposure(key, data)["state"] for key in "abcd"],
                         ["not_detected", "unknown", "unknown", "intersected"])


class ScenarioTest(unittest.TestCase):
    def test_candidates_and_multi_cabin_scenario(self):
        assets = gpd.GeoDataFrame({"asset_id": ["a", "b", "c", "s", "isolated"],
                                    "category": ["substation"] * 3 + ["school"] * 2},
                                   geometry=[Point(x, 0) for x in [0, 500, 3000, 250, 6000]], crs=32632)
        edges = candidate_edges(assets, max_distance=1000)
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
