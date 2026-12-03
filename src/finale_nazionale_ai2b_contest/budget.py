from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from math import fsum, isfinite
from numbers import Integral, Real

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


METHOD_VERSION = "indirect-exposure-knapsack-v1"
DEFAULT_SOURCE = "hypothesis:budget:regional-v1"


@dataclass(frozen=True)
class InterventionParameters:
    cost_eur: int = 1_000_000
    effectiveness: float = 0.5
    cost_source: str = DEFAULT_SOURCE
    cost_basis: str = "hypothesis"
    effectiveness_source: str = DEFAULT_SOURCE

    def __post_init__(self) -> None:
        if not _is_whole_euro(self.cost_eur) or self.cost_eur <= 0:
            raise ValueError("Il costo dell’intervento deve essere positivo e in euro interi.")
        if (
            not isinstance(self.effectiveness, Real)
            or isinstance(self.effectiveness, bool)
            or not isfinite(self.effectiveness)
            or not 0 <= self.effectiveness <= 1
        ):
            raise ValueError("L’efficacia simulata deve essere compresa tra 0 e 1.")
        if not self.cost_source or not self.cost_basis or not self.effectiveness_source:
            raise ValueError("Ogni intervento deve indicare la provenienza di costo ed efficacia.")


def optimize_budget(
    rows: Iterable[dict],
    budget_eur: int,
    *,
    unavailable_cabins: Iterable[str] | None = None,
    parameters: Mapping[str, InterventionParameters] | None = None,
    max_interventions: int | None = None,
) -> dict:
    """Optimize the reduction in simulated indirect exposure for one scenario.

    `max_interventions` adds the constraint «at most K interventions» (top-K of the cabins, guide §3.7).
    """
    if not _is_whole_euro(budget_eur) or budget_eur < 0:
        raise ValueError("Il budget deve essere non negativo e in euro interi.")
    if max_interventions is not None and (not _is_whole_euro(max_interventions) or max_interventions < 0):
        raise ValueError("Il numero massimo di interventi deve essere un intero non negativo.")

    budget_eur = int(budget_eur)
    unique_rows = {row["structure_id"]: row for row in rows}
    contributions = {
        structure_id: {
            edge["cabin_id"]: 100 * row["criticality"] * edge["relative_weight"]
            for edge in row["candidates"]
            if edge["assumed_unavailable"]
        }
        for structure_id, row in sorted(unique_rows.items())
    }
    cabin_ids = set(unavailable_cabins or ())
    for edges in contributions.values():
        cabin_ids.update(edges)

    options = parameters or {}
    default = InterventionParameters()
    interventions = []
    for cabin_id in sorted(cabin_ids):
        action = options.get(cabin_id, default)
        reductions = {
            structure_id: edges[cabin_id] * action.effectiveness
            for structure_id, edges in contributions.items()
            if cabin_id in edges and edges[cabin_id] * action.effectiveness > 0
        }
        interventions.append({
            "cabin_id": cabin_id,
            **asdict(action),
            "cost_eur": int(action.cost_eur),
            "effectiveness": float(action.effectiveness),
            "priority_reduction": fsum(reductions.values()),
            "beneficiary_structure_ids": list(reductions),
            "beneficiary_terms": [{
                "structure_id": structure_id, "criticality": unique_rows[structure_id]["criticality"],
                "edge_weight": contributions[structure_id][cabin_id] / (100 * unique_rows[structure_id]["criticality"]),
                "reduction_points": reduction,
            } for structure_id, reduction in reductions.items()],
        })

    selected = _choose_interventions(interventions, budget_eur, max_interventions)
    applied_effectiveness = {
        action["cabin_id"]: action["effectiveness"]
        for action in interventions
        if action["cabin_id"] in selected
    }
    structures = []
    baselines = []
    reductions = []
    beneficiaries = []
    for structure_id, edges in contributions.items():
        row = unique_rows[structure_id]
        baseline = fsum(edges.values())
        reduction = fsum(value * applied_effectiveness.get(cabin_id, 0) for cabin_id, value in edges.items())
        unknown = row["priority"] is None
        baselines.append(baseline)
        reductions.append(reduction)
        if reduction > 0:
            beneficiaries.append(structure_id)
        structures.append({
            "structure_id": structure_id,
            "baseline_priority": None if unknown else round(baseline, 2),
            "residual_priority": None if unknown else round(max(0, baseline - reduction), 2),
            "priority_reduction": None if unknown else round(reduction, 2),
            "direct_exposure": row["direct_exposure"],
        })

    spent = sum(action["cost_eur"] for action in interventions if action["cabin_id"] in selected)
    for action in interventions:
        action["selected"] = action["cabin_id"] in selected
        action["priority_reduction"] = round(action["priority_reduction"], 2)

    baseline_total = fsum(baselines)
    reduction_total = fsum(reductions)
    return {
        "method_version": METHOD_VERSION,
        "budget_eur": budget_eur,
        "max_interventions": max_interventions,
        "spent_eur": spent,
        "remaining_eur": budget_eur - spent,
        "baseline_priority": round(baseline_total, 2),
        "residual_priority": round(max(0, baseline_total - reduction_total), 2),
        "priority_reduction": round(reduction_total, 2),
        "beneficiary_structure_ids": beneficiaries,
        "selected_cabin_ids": sorted(selected),
        "interventions": interventions,
        "structures": structures,
    }


def _choose_interventions(interventions: list[dict], budget_eur: int, max_interventions: int | None = None) -> set[str]:
    # Upscale to integer millionths of a point so the subsequent solves retain the optimum.
    choices = [
        (action["cabin_id"], action["cost_eur"], round(action["priority_reduction"] * 1_000_000))
        for action in interventions
        if action["cost_eur"] <= budget_eur and round(action["priority_reduction"] * 1_000_000) > 0
    ]
    if not choices:
        return set()
    if max_interventions == 0:
        return set()
    cabin_ids, cost_values, benefit_values = zip(*choices, strict=True)
    if sum(cost_values) <= budget_eur and (max_interventions is None or len(choices) <= max_interventions):
        return set(cabin_ids)

    costs = np.asarray(cost_values, dtype=np.float64)
    benefits = np.asarray(benefit_values, dtype=np.float64)
    budget_constraint = LinearConstraint(costs, 0, budget_eur)
    limits = [budget_constraint]
    if max_interventions is not None:
        limits.append(LinearConstraint(np.ones(len(choices)), 0, max_interventions))
    solution = _solve(-benefits, limits)
    optimum = round(benefits @ solution)
    benefit_constraint = LinearConstraint(benefits, optimum, optimum)
    cheapest = _solve(costs, [*limits, benefit_constraint])
    optimum_cost = round(costs @ cheapest)
    cost_constraint = LinearConstraint(costs, optimum_cost, optimum_cost)

    # Stable ID order makes equivalent plans repeatable and favors lower-ranked IDs.
    id_order = np.arange(1, len(choices) + 1, dtype=np.float64)
    chosen = _solve(id_order, [*limits, benefit_constraint, cost_constraint])
    return {cabin_id for cabin_id, is_selected in zip(cabin_ids, chosen, strict=True) if is_selected}


def _solve(objective: np.ndarray, constraints: list[LinearConstraint]) -> np.ndarray:
    result = milp(
        objective,
        integrality=np.ones(len(objective)),
        bounds=Bounds(0, 1),
        constraints=constraints,
        options={"mip_rel_gap": 0},
    )
    if not result.success:
        raise ValueError("Non è stato possibile calcolare una combinazione ottima per questo budget.")
    return result.x > 0.5


def _is_whole_euro(amount: object) -> bool:
    return isinstance(amount, Integral) and not isinstance(amount, bool)
