"""Interpreta le domande della chat e ricava argomenti per il registro dei tool."""

import re

from .domino import CRITICALITY

ASSET_ID = re.compile(r"\b(?:node|way|relation)/\d+\b", re.IGNORECASE)
BUDGET = re.compile(r"\b(?:budget|cost[oi]|spes[ae]|eur[oi]|fond[oi]|finanzi\w*|investi\w*|intervent\w*)\b|€")
CABINS = re.compile(r"\b(?:cabin[ae]|sottostazion\w*|primari[ae])\b")
RANK = re.compile(r"\b(?:top\b|classifica|ranking|prim[ei]\s+\d+)")
CATEGORIES = {
    "hospital": r"\bospedal\w*",
    "nursing_home": r"\brsa\b|\bcase? di riposo\b",
    "school": r"\b(?:scuol|scolast)\w*",
}
EXPOSURES = {
    "flooded_area": "intersezione con area allagata osservata (EMS)",
    "flood_trace": "intersezione con traccia di allagamento osservata (EMS)",
    "simulated_intersection": "intersezione con area alluvionale simulata",
    "indirect_possible": "possibile esposizione indiretta",
    "upstream_possible": "possibile dipendenza a monte",
}


def budget_requested(text: str) -> bool:
    intent = re.sub(r"\b(?:senza (?:considerare|includere|parlare (?:di|del))|escludendo)\s+"
                    r"(?:(?:il|i|la|le)\s+)?(?:budget|cost[oi]|spes[ae])\b", "", text)
    return bool(BUDGET.search(intent) or re.search(
        r"perch[ée].*\b(?:scelt[ei]|selezionat[ei])\b.*\b(?:struttur\w*|cabin[ae]|altr[ei])\b", intent,
    ))


def local_route(question: str) -> str | None:
    text = question.casefold()
    if re.search(r"tariff\w*|\b(?:bollett[ae]|meteo|previsioni del tempo)\b", text):
        return None
    if re.search(r"\bcer\b|comunità energetic|quale area convenzionale|\bcod_ac\b", text):
        return "energy_resources"
    if re.search(r"suscettibil|punteggio\s+(?:ml|sperimentale)", text):
        if not re.search(r"\b(?:roc[- ]?auc|baseline|metriche|validazione|addestramento|gate)\b", text):
            return "flood_susceptibility"
    if re.search(r"modello\s+(?:ml|predittivo|di suscettibil)|\b(?:roc[- ]?auc|baseline|gate)\b|"
                 r"(?:metriche|accurat|prestazion|validazion).*modello", text):
        return "model_summary"
    if budget_requested(text):
        ranks_cabins = RANK.search(text) and CABINS.search(text) and not re.search(r"massimo\s+0\b", text)
        return "top_k_substations" if ranks_cabins else "optimize_budget"
    if re.search(r"\b(?:simula|simulare|spegni|ipotizz\w*)\b|se\s+[^?.]*"
                 r"(?:saltasse|salta|mancasse|croll\w*|fosse indisponibile|fuori servizio|guast\w*|si spegn\w*)", text) and (
            CABINS.search(text) or ASSET_ID.search(text) or re.search(r"fuori servizio|indisponibil", text)):
        return "simulate_outage"
    if re.search(r"\bperch[ée]\b.*\b(?:cabin[ae]|sottostazion\w*)\b.*(?:critic|impatto|punteggio|priorit)", text):
        return "structures_at_risk"
    if CABINS.search(text) and (RANK.search(text) or re.search(r"cabin[ae].*(?:impatto|critich|criticità)", text)):
        return "top_k_substations"
    if RANK.search(text) or re.search(r"\bstrutture\b.*\b(?:in cima|più critiche|prioritarie)\b", text):
        return "top_k_structures"
    if re.search(r"\b(?:quali|quante|elenca|mostra)\b.*\bstrutture\b", text) and CABINS.search(text):
        return "structures_at_risk"
    if re.search(r"catena|dipend|collegament|collegat|servon|come (?:si |viene )?calcol|"
                 r"(?:priorit|criticità|punteggio|rischio).*?\b(?:della (?:struttura|scuola)|dell['’](?:ospedale|rsa)|di (?:questa|questo))",
                 text) or ASSET_ID.search(text):
        return "explain_chain"
    if re.search(r"\bperch[ée]\b.*(?:priorit|struttur|rischio|critic|ospedal|scuol|\brsa\b)", text):
        return "explain_chain"
    if re.search(r"struttur|rischio|priorit|esposizion|allagat|alluvion", text) or any(
            re.search(pattern, text) for pattern in CATEGORIES.values()):
        return "structures_at_risk"
    return None


def resolve_municipality(question, model, fallback: str | None) -> str | None:
    text = question.casefold()
    if re.search(r"\b(?:tutta la regione|in emilia[- ]romagna)\b", text):
        return None
    matches = [
        (len(row.name), row.municipality_id)
        for row in model.municipalities[["name", "municipality_id"]].itertuples(index=False)
        if (row.name.casefold() in text and re.search(rf"(?<!\w){re.escape(row.name.casefold())}(?!\w)", text))
        or re.search(rf"(?<![\d/]){re.escape(row.municipality_id)}(?!\d)", text)
    ]
    if matches:
        return max(matches)[1]
    if re.search(r"\bcomune\s+di\s+\w+", text):
        raise ValueError("Il comune richiesto è fuori dal perimetro regionale o non è riconosciuto.")
    return fallback


def named_assets(text, model, categories) -> list[str]:
    matches = []
    for key, record in model.records.items():
        name = (record.get("name") or "").casefold()
        if record["category"] in categories and len(name) >= 4 and name in text:
            match = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text)
            if match:
                matches.append((match.span(), key))
    return [
        key for (start, end), key in matches
        if not any(a <= start and end <= b and (a, b) != (start, end) for (a, b), _ in matches)
    ]


def asset_target(ids: list[str], fallback: str | None, label: str) -> str:
    if len(ids) > 1:
        raise ValueError(f"Sono emersi più elementi. Indica un solo ID OSM per {label}.")
    if ids:
        return ids[0]
    if fallback:
        return fallback
    raise ValueError(f"Indica il nome esatto o l’ID OSM per {label}.")


def budget_amount(text: str, fallback: int) -> int:
    if re.search(r"\bun milione\b", text):
        return 1_000_000
    amount = re.search(r"(?:€\s*)?(\d+(?:[.,]\d+)*)(?:\s*(milion[ei]|mila|mln|k)\b)?\s*(?:€|eur[oi]\b|eur\b)", text)
    if amount is None:
        amount = re.search(r"\b(\d+(?:[.,]\d+)*)\s*(milion[ei]|mila|mln|k)\b", text)
    if amount is None:
        prefixed = re.search(r"(?:€\s*|\bbudget\s+(?:di\s+)?)(\d+(?:[.,]\d+)*)", text)
        return _whole_eur(prefixed[1], None) if prefixed else fallback
    return _whole_eur(amount[1], amount[2])


def _whole_eur(value: str, unit: str | None) -> int:
    from decimal import Decimal

    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", value) or (not unit and re.fullmatch(r"\d{1,3}(?:,\d{3})+", value)):
        literal = value.replace(".", "").replace(",", "")
    elif re.fullmatch(r"\d+(?:\.\d{3})*(?:,\d+)?", value) and "," in value:
        literal = value.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d+(?:\.\d+)?", value):
        literal = value
    else:
        raise ValueError("Indica il budget in euro interi, ad esempio 1.500.000 €.")
    multiplier = 10**3 if unit in {"mila", "k"} else 10**6 if unit else 1
    amount = Decimal(literal) * multiplier
    if amount != int(amount):
        raise ValueError("Indica il budget in euro interi.")
    return int(amount)


def tool_arguments(tool: str, question: str, context, query: dict) -> dict:
    text = question.casefold()
    model, scenario = context.model, context.scenario
    focus = query["structure_id"]
    ids = list(dict.fromkeys(model.resolve(key) for key in query["asset_ids"]))
    k_match = re.search(r"\b(?:top[-\s]*|prim[ei]\s+|k\s*=\s*)(\d+)\b", text)
    k = int(k_match[1]) if k_match else None
    limit_match = re.search(r"\b(?:elenca|mostra|quali sono i primi|quali sono le prime)\s+(\d+)\b", text)
    limit = int(limit_match[1]) if limit_match else 10

    if tool in {"structures_at_risk", "top_k_structures"}:
        area = resolve_municipality(text, model, query["municipality_id"])
        province = query["province_id"] if area is None and not re.search(r"\b(?:tutta la regione|in emilia[- ]romagna)\b", text) else None
        categories = [key for key, pattern in CATEGORIES.items() if re.search(pattern, text)]
        healthcare = set(categories) == {"hospital", "nursing_home"} or bool(re.search(r"\bsanitar\w*", text))
        exposure = None
        if re.search(r"tracc[ei]\w* (?:di )?(?:allagament|pien)", text):
            exposure = "flood_trace"
        elif re.search(r"\bindirett", text):
            exposure = "indirect_possible"
        elif re.search(r"\ba monte\b", text):
            exposure = "upstream_possible"
        elif re.search(r"allagat|alluvion.*simulat|esposizion\w* dirett", text):
            exposure = "simulated_intersection" if scenario.simulated_intersections is not None else "flooded_area"
        filters = {"municipality_id": area, "province_id": province, "healthcare_only": healthcare,
                   "categories": categories, "exposure": exposure}
        if tool == "top_k_structures":
            return {**filters, "k": 10 if k is None else k}
        explicit_cabin = bool(ids) and all(model.records.get(key, {}).get("category") == "substation" for key in ids)
        if explicit_cabin or (CABINS.search(text) and re.search(r"dipend|collegat|candidat|servit|critic|impatto|punteggio|priorit", text)):
            ids = ids or named_assets(text, model, {"substation"})
            cabin = focus if model.records.get(focus, {}).get("category") == "substation" else None
            filters.update(cabin_id=asset_target(ids, cabin, "la cabina"))
        return {**filters, "limit": limit}

    if tool == "explain_chain":
        ids = ids or named_assets(text, model, CRITICALITY)
        fallback = focus if not re.search(r"\b(?:ospedale|rsa|scuola|struttura)\s+(?:di|san|santa)\s+\w+", text) else None
        if model.records.get(fallback, {}).get("category") not in CRITICALITY:
            fallback = None
        return {"structure_id": asset_target(ids, fallback, "la struttura")}

    if tool == "simulate_outage":
        ids = ids or named_assets(text, model, {"substation"})
        if not ids and model.records.get(focus, {}).get("category") == "substation":
            ids = [focus]
        if not ids:
            raise ValueError("Seleziona una cabina in mappa oppure indica il nome esatto o l’ID OSM delle cabine da simulare.")
        return {"cabin_ids": ids, "limit": limit}

    if tool in {"optimize_budget", "top_k_substations"}:
        explicit_cap = re.search(r"\b(?:al massimo|massimo|max|fino a)\s+(\d+)\s+(?:intervent\w*|cabin[ae])", text)
        if tool == "top_k_substations" and not budget_requested(text):
            return {"method": "impact", "k": 5 if k is None else k}
        budget = budget_amount(text, query.get("budget_eur", 1_500_000))
        cap = int(explicit_cap[1]) if explicit_cap else query.get("max_interventions")
        if tool == "top_k_substations":
            effective_k = min(k, cap) if k is not None and cap is not None else k if k is not None else cap
            return {"method": "interventions", "k": 5 if effective_k is None else effective_k, "budget_eur": budget}
        return {"budget_eur": budget, "max_interventions": cap}

    if tool in {"energy_resources", "flood_susceptibility"}:
        code = re.search(r"\bac\d{3}[a-z]\d{5}\b|(?<=cod_ac[ =])\w+", text)
        if tool == "energy_resources" and code:
            return {"cod_ac": code[0].upper()}
        ids = ids or named_assets(text, model, {*CRITICALITY, "substation"})
        return {"asset_id": asset_target(ids, focus, "la struttura o la cabina")}
    return {}
