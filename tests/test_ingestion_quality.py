import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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
