import unittest

from finale_nazionale_ai2b_contest.budget import InterventionParameters, optimize_budget


def structure(structure_id, criticality, candidates, direct_state="flooded_area"):
    edges = [
        {"cabin_id": cabin_id, "relative_weight": weight, "assumed_unavailable": unavailable}
        for cabin_id, weight, unavailable in candidates
    ]
    score = 100 * criticality * sum(weight for _, weight, unavailable in candidates if unavailable)
    return {
        "structure_id": structure_id,
        "criticality": criticality,
        "priority": score if edges else None,
        "candidates": edges,
        "direct_exposure": {"state": direct_state, "flood_feature_ids": ["event:42"]},
    }


class BudgetTest(unittest.TestCase):
    def test_synthetic_preset_selects_a_and_c(self):
        rows = [
            structure("hospital", 1, [("a", 1, True)]),
            structure("rsa-a", 0.9, [("a", 1, True)]),
            structure("rsa-b", 0.9, [("b", 1, True)]),
            structure("school-a", 0.6, [("b", 1, True)]),
            structure("school-b", 0.6, [("c", 1, True)]),
        ]
        parameters = {
            cabin: InterventionParameters(cost_eur=millions * 1_000_000)
            for cabin, millions in [("a", 2), ("b", 3), ("c", 1)]
        }
        result = optimize_budget(rows, 4_000_000, parameters=parameters)
        self.assertEqual(result["selected_cabin_ids"], ["a", "c"])
        self.assertEqual(result["beneficiary_structure_ids"], ["hospital", "rsa-a", "school-b"])
        self.assertEqual(result["spent_eur"], 3_000_000)
        self.assertEqual(result["remaining_eur"], 1_000_000)
        self.assertEqual(result["baseline_priority"], 400)
        self.assertEqual(result["residual_priority"], 275)

    def test_overlapping_interventions_reduce_score_without_double_counting(self):
        used = structure("hospital", 1, [("a", 0.5, True), ("b", 0.5, True)])
        unknown = structure("other", 0.6, [], direct_state="unknown")
        result = optimize_budget([used, unknown, used], 2_000_000)

        self.assertEqual(result["selected_cabin_ids"], ["a", "b"])
        self.assertEqual(result["beneficiary_structure_ids"], ["hospital"])
        self.assertEqual(result["baseline_priority"], 100)
        self.assertEqual(result["residual_priority"], 50)
        self.assertEqual(result["structures"][0]["direct_exposure"], used["direct_exposure"])
        self.assertIsNone(result["structures"][1]["residual_priority"])

    def test_exact_optimizer_beats_a_greedy_ratio(self):
        rows = [structure(cabin, score, [(cabin, 1, True)]) for cabin, score in [("a", 0.9), ("b", 0.6), ("c", 0.6)]]
        parameters = {cabin: InterventionParameters(cost_eur=cost) for cabin, cost in [("a", 6), ("b", 5), ("c", 5)]}
        result = optimize_budget(rows, 10, parameters=parameters)

        self.assertEqual(result["selected_cabin_ids"], ["b", "c"])
        self.assertEqual(result["priority_reduction"], 60)

    def test_equal_benefit_prefers_lower_cost_then_stable_ids(self):
        rows = [structure(cabin, 0.6, [(cabin, 1, True)]) for cabin in ["c", "b", "a"]]
        parameters = {cabin: InterventionParameters(cost_eur=cost) for cabin, cost in [("a", 5), ("b", 4), ("c", 4)]}
        result = optimize_budget(rows, 5, parameters=parameters)

        self.assertEqual(result["selected_cabin_ids"], ["b"])
        self.assertEqual(result["remaining_eur"], 1)
        self.assertEqual(result, optimize_budget(reversed(rows), 5, parameters=parameters))

    def test_zero_budget_and_nonbeneficial_cabins(self):
        rows = [structure("school", 0.6, [("a", 0.5, True), ("b", 0.5, False)])]
        zero = optimize_budget(rows, 0, unavailable_cabins=["a", "c"])
        self.assertEqual(zero["selected_cabin_ids"], [])
        self.assertEqual(zero["residual_priority"], 30)
        self.assertEqual([action["cabin_id"] for action in zero["interventions"]], ["a", "c"])
        self.assertEqual(zero["interventions"][1]["priority_reduction"], 0)
        no_effect = optimize_budget(
            rows, 1_000_000, parameters={"a": InterventionParameters(effectiveness=0)},
        )
        self.assertEqual(no_effect["selected_cabin_ids"], [])
        self.assertEqual(no_effect["remaining_eur"], 1_000_000)

    def test_invalid_budget_or_intervention_values_are_rejected(self):
        for amount in [-1, 0.5, True]:
            with self.subTest(amount=amount), self.assertRaises(ValueError):
                optimize_budget([], amount)
        for effectiveness in [-0.1, 1.1, float("nan"), True]:
            with self.subTest(effectiveness=effectiveness), self.assertRaises(ValueError):
                InterventionParameters(effectiveness=effectiveness)


if __name__ == "__main__":
    unittest.main()
