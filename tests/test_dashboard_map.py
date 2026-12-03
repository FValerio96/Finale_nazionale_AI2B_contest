import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
from shapely.geometry import Point, box, mapping

from finale_nazionale_ai2b_contest.dashboard_map import CANDIDATE_COLOR, GRID_COLOR, map_selection, regional_map
from finale_nazionale_ai2b_contest.domino import Scenario
from finale_nazionale_ai2b_contest.scenarios import ScenarioRun

from helpers import synthetic_model


class MapSelectionTests(unittest.TestCase):
    def test_map_draws_graph_neighbors_of_assets_outside_the_scenario(self):
        model = synthetic_model({
            "node/1": {"category": "school", "cod_ac": None},
            "node/2": {"category": "substation", "substation_type": "primaria"},
            "node/3": {"category": "substation", "substation_type": "trasmissione"},
        }, [("node/2", "node/1")], hv_links=[("node/2", "node/3")])
        model.assets = gpd.GeoDataFrame(
            {"asset_id": list(model.records)}, geometry=[Point(x, 44) for x in (11, 11.02, 11.06)], crs="EPSG:4326",
        )
        area = box(10, 43, 12, 45)
        model.municipalities = gpd.GeoDataFrame({"municipality_id": ["037006"]}, geometry=[area], crs="EPSG:4326")
        model.package = Path("test.gpkg")
        model.report = {"output": {"sha256": "test"}}
        scenario = Scenario(None, frozenset(), "what_if", frozenset())
        run = ScenarioRun("test", "what_if", None, frozenset(), (), {}, scenario=scenario)
        layers = {"municipalities": {"type": "FeatureCollection", "features": [{
            "type": "Feature", "properties": {"name": "Comune", "municipality_id": "037006"}, "geometry": mapping(area),
        }]}}

        with patch("finale_nazionale_ai2b_contest.dashboard_map.map_layers", return_value=layers):
            for asset_id in ("node/1", "node/2"):
                with self.subTest(asset_id=asset_id):
                    selection = map_selection(model, scenario, asset_id)
                    view = regional_map(model, run, {"selected_cabin_ids": []}, {"037006"}, selection)
                    html = view.get_root().render()
                    self.assertGreater(html.count("domino-icon__node--focused"), 1)
                    self.assertIn(CANDIDATE_COLOR, html)
                    self.assertIn('"maxZoom": 16', html)
                    if asset_id == "node/2":
                        self.assertIn(GRID_COLOR, html)
                        self.assertIn("node/3", html)
