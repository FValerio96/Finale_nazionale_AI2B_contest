import json
import unittest

import geopandas as gpd
from shapely.geometry import LineString, Point, box

from finale_nazionale_ai2b_contest.openstreetmap import parse_voltages
from finale_nazionale_ai2b_contest.power_lines import build_hv_links, hv_graph_from_links, upstream_states

# 0,001° ≈ 80–110 m alle nostre latitudini.
STATIONS = {"T1": (12.00, 44.00), "T2": (12.10, 44.00), "P1": (12.05, 44.05), "P2": (12.05, 43.95), "P3": (12.15, 44.05)}


def station(lon, lat):
    return box(lon - 0.0002, lat - 0.0002, lon + 0.0002, lat + 0.0002)


class PowerLineTests(unittest.TestCase):
    def network(self):
        substations = gpd.GeoDataFrame({"asset_id": list(STATIONS)}, geometry=[station(*xy) for xy in STATIONS.values()], crs="EPSG:4326")
        segments = [("T1", "P1"), ("P1", "T2"), ("T1", "P2"), ("P2", "T2"), ("T2", "P3")]
        rows = []
        for number, (a, b) in enumerate(segments):
            (x1, y1), (x2, y2) = STATIONS[a], STATIONS[b]
            # Due tratte per collegamento, unite in un nodo intermedio (sostegno).
            middle = ((x1 + x2) / 2, (y1 + y2) / 2)
            rows.append({"line_id": f"way/{10 * number}", "max_voltage_v": 132_000, "node_refs": json.dumps([1000 + number, 5000 + number]),
                         "geometry": LineString([(x1 + 0.0003, y1), middle])})  # estremo entro 50 m dal poligono
            rows.append({"line_id": f"way/{10 * number + 1}", "max_voltage_v": 132_000, "node_refs": json.dumps([5000 + number, 2000 + number]),
                         "geometry": LineString([middle, (x2, y2)])})  # estremo dentro il poligono
        rows.append({"line_id": "way/999", "max_voltage_v": 15_000, "node_refs": json.dumps([1, 2]),
                     "geometry": LineString([STATIONS["P1"], STATIONS["P3"]])})  # MT: esclusa
        rows.append({"line_id": "way/998", "max_voltage_v": 132_000, "node_refs": json.dumps([3, 4]),
                     "geometry": LineString([(12.0, 44.003), (12.05, 44.053)])})  # estremi a ~330 m: non agganciata
        lines = gpd.GeoDataFrame(rows, crs="EPSG:4326")
        return build_hv_links(lines, substations)

    def test_snapping_joins_segments_and_skips_medium_voltage(self):
        links, report = self.network()
        pairs = {(link["a"], link["b"]) for link in links}
        self.assertEqual(pairs, {("P1", "T1"), ("P1", "T2"), ("P2", "T1"), ("P2", "T2"), ("P3", "T2")})
        self.assertEqual(report["hv_lines"], 11)
        self.assertNotIn("way/999", {line for link in links for line in link["line_ids"]})

    def test_meshed_network_isolation(self):
        links, _ = self.network()
        graph = hv_graph_from_links(links, STATIONS)
        primaries = ["P1", "P2", "P3"]
        sources = {"T1", "T2"}
        one = upstream_states(graph, primaries, sources, {"T1"}, set())
        self.assertEqual({k: v["state"] for k, v in one.items()}, {"P1": "connected", "P2": "connected", "P3": "connected"})
        both = upstream_states(graph, primaries, sources, {"T1", "T2"}, set())
        self.assertEqual({k: v["state"] for k, v in both.items()}, {"P1": "isolated", "P2": "isolated", "P3": "isolated"})
        # T2 sconosciuta: P3 dipende solo da T2 → stato a monte sconosciuto; P1 resta collegata tramite T1.
        unknown = upstream_states(graph, primaries, sources, set(), {"T2"})
        self.assertEqual(unknown["P3"]["state"], "unknown")
        self.assertEqual(unknown["P1"]["state"], "connected")
        self.assertEqual(upstream_states(graph, ["P1"], sources, {"P1"}, set())["P1"]["state"], "not_needed")

    def test_voltage_parsing(self):
        self.assertEqual(parse_voltages("380000;132000"), [380000, 132000])
        self.assertEqual(parse_voltages("132 kV"), [132000])
        self.assertEqual(parse_voltages(None), [])
