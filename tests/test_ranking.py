import unittest

from finale_nazionale_ai2b_contest.budget import optimize_budget
from finale_nazionale_ai2b_contest.ranking import top_k_structures, top_k_substations

from helpers import synthetic_model


def row(structure_id, priority, criticality=0.6, direct=False):
    return {"structure_id": structure_id, "priority": priority, "criticality": criticality, "category": "school",
            "name": structure_id, "flags": {"direct": direct}}


class RankingTests(unittest.TestCase):
    def test_stable_order_ties_and_unknown_kept_apart(self):
        rows = [row("way/3", 60), row("way/1", 60), row("way/9", 100, 1.0), row("way/5", None), row("way/2", 60, direct=True)]
        first = top_k_structures(rows, 3)
        self.assertEqual(first, top_k_structures(list(reversed(rows)), 3))
        self.assertEqual([item["structure_id"] for item in first["items"]], ["way/9", "way/2", "way/1"])
        self.assertTrue(first["tie_cut"])  # way/1 e way/3 sono ex aequo e K=3 li separa
        self.assertEqual(first["tied_outside_k"], ["way/3"])
        self.assertEqual(first["to_verify"], ["way/5"])
        self.assertNotIn(None, [item["priority"] for item in top_k_structures(rows, 10)["items"]])

    def test_max_interventions_picks_one_of_two_equivalent_cabins(self):
        # Caso T8: due primarie servono le stesse strutture (come Conselice e Conselice Est).
        records = {"k1": {"category": "substation", "substation_type": "primaria"},
                   "k2": {"category": "substation", "substation_type": "primaria"},
                   "mazzanti": {"category": "school"}, "hospital": {"category": "hospital"}}
        exposure = {"flood_intersections": {"k1": ["S:1"], "k2": ["S:2"]},
                    "assessed_coverage": {key: [1] for key in records}}
        model = synthetic_model(records, [("k1", "mazzanti"), ("k2", "mazzanti"), ("k1", "hospital"), ("k2", "hospital")], exposure=exposure)
        scenario = model.scenario("S")
        rows = model.structures_at_risk(None, scenario)
        plan = optimize_budget(rows, 10_000_000, unavailable_cabins=scenario.unavailable, max_interventions=1)
        self.assertEqual(len(plan["selected_cabin_ids"]), 1)
        self.assertEqual(plan["selected_cabin_ids"], ["k1"])  # a parità, ID minore
        self.assertEqual(sorted(plan["beneficiary_structure_ids"]), ["hospital", "mazzanti"])
        self.assertEqual(plan["priority_reduction"], round(0.5 * (50 + 30), 2))  # Mazzanti contato una volta
        result = top_k_substations(model, scenario, 1, method="interventions", budget_eur=10_000_000, rows=rows)
        self.assertEqual(result["selected_cabin_ids"], ["k1"])

    def test_impact_ranking(self):
        records = {"k1": {"category": "substation", "substation_type": "primaria"},
                   "k2": {"category": "substation", "substation_type": "primaria"},
                   "h": {"category": "hospital"}, "s": {"category": "school"}}
        model = synthetic_model(records, [("k1", "h"), ("k2", "s")], exposure={"assessed_coverage": {key: [1] for key in records}})
        result = top_k_substations(model, model.scenario("S"), 2)
        self.assertEqual([(item["cabin_id"], item["impact"]) for item in result["items"]], [("k1", 100.0), ("k2", 60.0)])
