"""Top-K di strutture e cabine (D8, guida §3.7)."""
from dataclasses import replace

from .budget import InterventionParameters, optimize_budget
from .domino import CRITICALITY, ELIGIBLE, DominoModel, Scenario, rank_key

RANKING_VERSION = "top-k-v1"


def tie_key(row: dict) -> tuple:
    return (row["priority"], row["criticality"], bool(row.get("flags", {}).get("direct")))


def top_k_structures(rows: list[dict], k: int) -> dict:
    """Ordine deterministico; ex aequo in `tie_group`; priorità `None` in `to_verify`, mai nel top-K."""
    if not isinstance(k, int) or k < 0:
        raise ValueError("K deve essere un intero non negativo.")
    known = sorted((row for row in rows if row.get("priority") is not None), key=rank_key)
    unknown = sorted(row["structure_id"] for row in rows if row.get("priority") is None)
    groups, previous, group = [], None, -1
    for row in known:
        key = tie_key(row)
        if key != previous:
            group += 1
            previous = key
        groups.append(group)
    items = [
        {"rank": index + 1, "structure_id": row["structure_id"], "name": row.get("name"), "category": row["category"],
         "priority": row["priority"], "tie_group": groups[index],
         "direct": bool(row.get("flags", {}).get("direct"))}
        for index, row in enumerate(known[:k])
    ]
    cut = k < len(known) and k > 0 and groups[k - 1] == groups[k]
    tied_outside = [row["structure_id"] for i, row in enumerate(known) if i >= k and k > 0 and groups[i] == groups[k - 1]]
    return {"version": RANKING_VERSION, "k": k, "items": items, "tie_cut": cut, "tied_outside_k": tied_outside,
            "to_verify": unknown, "ranked_total": len(known)}


def indirect_load(model: DominoModel, scenario: Scenario, structure_ids) -> tuple[float, int]:
    """Σ peso × E_ind sulle strutture date; le E_ind sconosciute sono contate a parte."""
    total, unknown = 0.0, 0
    for structure_id in structure_ids:
        row = model.explain_chain(structure_id, scenario)
        if row["E_ind"] is None:
            unknown += 1
        else:
            total += row["criticality"] * row["E_ind"]
    return total, unknown


def top_k_substations(model: DominoModel, scenario: Scenario, k: int, *, method: str = "impact",
                      budget_eur: int | None = None, parameters: dict | None = None, rows: list[dict] | None = None) -> dict:
    if not isinstance(k, int) or k < 0:
        raise ValueError("K deve essere un intero non negativo.")
    if method == "interventions":
        if rows is None:
            rows = model.structures_at_risk(None, scenario)
        budget = 10**12 if budget_eur is None else budget_eur
        plan = optimize_budget(rows, budget, unavailable_cabins=scenario.unavailable, parameters=parameters,
                               max_interventions=k)
        return {"version": RANKING_VERSION, "method": "interventions", "k": k, "budget_eur": budget_eur,
                "selected_cabin_ids": plan["selected_cabin_ids"], "priority_reduction": plan["priority_reduction"],
                "beneficiary_structure_ids": plan["beneficiary_structure_ids"], "plan": plan}
    if method != "impact":
        raise ValueError("Metodo sconosciuto: usa «impact» o «interventions».")

    eligible = [
        cabin for cabin, record in model.records.items()
        if record.get("category") == "substation" and record.get("substation_type") in ELIGIBLE
        and cabin not in scenario.unavailable and cabin not in scenario.unknown and model.graph.out_degree(cabin) > 0
    ]
    baseline_upstream = model.upstream(scenario)
    results = []
    for cabin in eligible:
        variant = replace(scenario, unavailable=scenario.unavailable | {cabin})
        after_upstream = model.upstream(variant)
        newly_isolated = {
            key for key, value in after_upstream.items()
            if value["state"] == "isolated" and baseline_upstream.get(key, {}).get("state") != "isolated"
        }
        affected = set(model.graph.successors(cabin))
        for key in newly_isolated:
            affected.update(model.graph.successors(key))
        before, unknown_before = indirect_load(model, scenario, affected)
        after, unknown_after = indirect_load(model, variant, affected)
        results.append({
            "cabin_id": cabin, "name": model.records[cabin].get("name"),
            "substation_type": model.records[cabin].get("substation_type"),
            "impact": round(100 * (after - before), 2), "structures": len(affected),
            "newly_isolated_primaries": sorted(newly_isolated), "structures_with_unknown_indirect": unknown_after,
            "structure_ids": sorted(affected), "baseline_indirect_load": before, "simulated_indirect_load": after,
            "baseline_unknown_indirect": unknown_before,
        })
    results.sort(key=lambda row: (-row["impact"], row["cabin_id"]))
    groups, previous, group = [], None, -1
    for row in results:
        if row["impact"] != previous:
            group += 1
            previous = row["impact"]
        groups.append(group)
    for index, row in enumerate(results):
        row["rank"], row["tie_group"] = index + 1, groups[index]
    cut = 0 < k < len(results) and groups[k - 1] == groups[k]
    return {"version": RANKING_VERSION, "method": "impact", "k": k, "items": results[:k], "tie_cut": cut,
            "evaluated_cabins": len(results),
            "definition": "aumento di 100 × Σ peso × E_ind se la cabina diventasse indisponibile"}


__all__ = ["top_k_structures", "top_k_substations", "CRITICALITY", "InterventionParameters"]
