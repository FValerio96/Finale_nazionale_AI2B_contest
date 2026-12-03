import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, box

from finale_nazionale_ai2b_contest.gse import EnergyResources, assign_areas, read_cer

from helpers import synthetic_model

CER = Path("data") / "B_energia" / "gse_cer_italia_20251231.xlsx"


class AreaTests(unittest.TestCase):
    def test_each_asset_gets_one_area_and_gaps_are_reported(self):
        areas = gpd.GeoDataFrame({"cod_ac": ["AC2", "AC1"]}, geometry=[box(0, 0, 2, 2), box(1, 0, 3, 2)], crs="EPSG:4326")
        assets = gpd.GeoDataFrame({"asset_id": ["a", "b", "c"]}, geometry=[Point(0.5, 1), Point(1.5, 1), Point(9, 9)], crs="EPSG:4326")
        codes, report = assign_areas(assets, areas)
        self.assertEqual(list(codes), ["AC2", "AC1", None])  # sovrapposizione: codice minore, in modo riproducibile
        self.assertEqual(report["assets_without_area"], 1)
        self.assertEqual(report["assets_in_multiple_areas"], 1)


class CerTests(unittest.TestCase):
    def test_decimal_comma_and_link_only_through_area(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "B_energia" / "cer.xlsx"
            path.parent.mkdir()
            pd.DataFrame({
                "Denominazione Comunità": ["CER Uno", "CER Uno", "CER Due"],
                "Area_Convenzionale": ["AC1", "AC1", "AC2"],
                "Comune": ["LUGO", "LUGO", "FAENZA"],
                "Potenza totale (kW)": ["1.234,5", "10", "7,5"],
                "Latitudine": ["44,42", "44,42", "44,28"],
                "Longitudine": ["11,91", "11,91", "11,88"],
            }).to_excel(path, index=False)
            frame, report = read_cer(path)
        self.assertEqual(report["rows"], 3)
        self.assertEqual(list(frame["power_kw"]), [1234.5, 10.0, 7.5])
        self.assertEqual(frame["cer_id"].nunique(), 3)
        self.assertEqual(report["configurations_sharing_name_area_municipality"], 1)

    @unittest.skipUnless(CER.is_file(), "elenco CER reale assente")
    def test_real_file_has_904_rows(self):
        frame, report = read_cer(CER)
        self.assertEqual(report["rows"], 904)
        self.assertGreater(report["decimal_comma_values"]["Latitudine"], 0)

    def test_removing_cer_does_not_change_priorities(self):
        records = {"k": {"category": "substation", "substation_type": "primaria"}, "h": {"category": "hospital"}}
        model = synthetic_model(records, [("k", "h")], exposure={"flood_intersections": {"k": ["S:1"]}, "assessed_coverage": {"h": [1], "k": [1]}})
        with_cer = model.explain_chain("h", model.scenario("S"))["priority"]
        model.energy = EnergyResources.__new__(EnergyResources)
        model.energy.frame = pd.DataFrame({"cod_ac": ["AC1"], "cer_id": ["cer:x"], "name": ["CER"]})
        self.assertEqual(model.explain_chain("h", model.scenario("S"))["priority"], with_cer)
        self.assertEqual(len(model.energy.for_area("AC1")), 1)
