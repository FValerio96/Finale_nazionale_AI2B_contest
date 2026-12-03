import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
from shapely.geometry import Point, box

from finale_nazionale_ai2b_contest.dedup import deduplicate
from finale_nazionale_ai2b_contest.prepare import read_idrogeo


class IdroGeoQualityTests(unittest.TestCase):
    def test_codes_decimal_commas_missing_bad_lines_and_duplicates(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dirty.csv"
            path.write_text(
                'cod_reg,cod_prov,pro_com,comune,aridp3_p,pop_idr_p3\n'
                '08,039,39008.0,Conselice,"47,619",1888\n'
                '8,39,039008,Conselice,47.619,1888\n'
                '8,39,39001,Alfonsine,,abc\n'
                '8,39,39002,Bagnacavallo,10,101\n'
                '8,39,039002,Bagnacavallo,15,101\n'
                '8,39,unknown,,1,2\n'
                '8,39,39004,Brisighella,1,2,campo extra\n', encoding="utf-8",
            )
            values, quality = read_idrogeo(path)
        self.assertEqual(list(values["municipality_id"]), ["039008", "039001"])
        self.assertAlmostEqual(values.iloc[0]["aridp3_p"], 47.619)
        self.assertTrue(values.iloc[1][["aridp3_p", "pop_idr_p3"]].isna().all())
        self.assertEqual(quality["malformed_idrogeo_rows"], 1)
        self.assertEqual(quality["invalid_idrogeo_codes"], 1)
        self.assertEqual(quality["invalid_idrogeo_values"], {"pop_idr_p3": 1})
        self.assertEqual(quality["duplicate_idrogeo_codes"], ["039002", "039008"])
        self.assertEqual(quality["conflicting_idrogeo_codes"], ["039002"])


class DeduplicationTests(unittest.TestCase):
    """D5: casi analoghi a «118 Romagna», «CRA Madonna del Cantone» e alla cabina doppia di Faenza."""

    def frame(self):
        # Coordinate in gradi vicino a Faenza: 0,0001° ≈ 8 m.
        rows = [
            ("node/9289552951", "hospital", "118 Romagna", None, Point(11.8800, 44.2850)),
            ("way/1006908493", "hospital", "118 Romagna", None, box(11.87995, 44.28495, 11.88005, 44.28505)),
            ("way/1006908494", "hospital", "118  romagna", None, box(11.88010, 44.28495, 11.88020, 44.28505)),
            ("node/4774382536", "nursing_home", "CRA Madonna del Cantone", None, Point(11.9000, 44.3000)),
            ("way/1006908516", "nursing_home", "CRA Madonna del Cantone", None, box(11.89995, 44.29995, 11.90005, 44.30005)),
            ("relation/19937286", "substation", None, "senza_tipo", Point(11.8600, 44.2700)),
            ("way/203489086", "substation", "Faenza", "primaria", Point(11.86005, 44.27002)),
            ("way/1", "school", "Scuola A", None, Point(11.9500, 44.3000)),
            ("way/2", "school", "Scuola B", None, Point(11.95030, 44.3000)),
            ("way/3", "school", "Scuola C", None, Point(11.9700, 44.3000)),
        ]
        return gpd.GeoDataFrame([{"asset_id": a, "category": c, "name": n, "substation_type": t, "geometry": g} for a, c, n, t, g in rows],
                                crs="EPSG:4326")

    def test_merges_aliases_possible_duplicates_and_conflicts(self):
        kept, report = deduplicate(self.frame())
        groups = {row["representative"]: row["aliases"] for row in report["merge_groups"]}
        self.assertEqual(groups["way/1006908493"], ["way/1006908494", "node/9289552951"])
        self.assertEqual(groups["way/1006908516"], ["node/4774382536"])
        self.assertEqual(groups["way/203489086"], ["relation/19937286"])  # la primaria resta il rappresentante
        self.assertEqual(report["merged_records"], 4)
        issues = dict(zip(kept["asset_id"], map(json.loads, kept["data_issues"]), strict=True))
        self.assertIn("possible_duplicate", issues["way/1"])
        self.assertIn("possible_duplicate", issues["way/2"])
        self.assertEqual(issues["way/3"], [])
        self.assertIn("category_conflict_name", issues["way/1006908493"])  # «118» come ospedale
        self.assertEqual(json.loads(kept.set_index("asset_id").loc["way/1006908493", "aliases"]),
                         ["way/1006908494", "node/9289552951"])


if __name__ == "__main__":
    unittest.main()
