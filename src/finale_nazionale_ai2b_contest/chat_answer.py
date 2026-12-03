"""Trasforma i risultati dei tool in fatti citabili e prove riproducibili."""

from .agent import euro, number
from .chat_query import EXPOSURES
from .domino import SCORE_VERSION
from .evidence import build_evidence, upstream_evidence

CATEGORY_LABELS = {"hospital": "ospedali", "nursing_home": "RSA", "school": "scuole"}
EXPOSURE_LABELS = {
    "flooded_area": "in area allagata osservata (EMS)",
    "flood_trace": "in traccia di allagamento osservata (EMS)",
    "not_detected": "senza intersezioni nella copertura EMS analizzata",
    "unknown": "con dato di esposizione diretta sconosciuto",
    "simulated_intersection": "nell’area alluvionale simulata",
    "outside_simulated_area": "fuori dall’area alluvionale simulata",
}
UPSTREAM_LABELS = {
    "isolated": "isolata a monte nella rete AT ricostruita da OSM",
    "connected": "con un percorso verso una stazione di trasmissione nella rete AT OSM",
    "unknown": "con stato a monte sconosciuto",
}


def asset_name(model, key: str) -> str:
    name = model.records.get(key, {}).get("name")
    return f"{name} ({key})" if name and name != key else key


def _value(value) -> str:
    if value is None:
        return "sconosciuto"
    displayed = f"{value:.6f}".rstrip("0").rstrip(".")
    return ("≈ " if float(displayed) != value else "") + displayed.replace(".", ",")


def _priority_reason(row: dict) -> str:
    lower, upper = number(row["priority_lower"]), number(row["priority_upper"])
    priority = "sconosciuta" if row["priority"] is None else f"{number(row['priority'])} punti"
    direct, indirect = row["E_dir"], row["E_ind"]
    if row["priority"] is None:
        missing = []
        if direct is None:
            missing.append("l’esposizione diretta")
        if indirect is None:
            missing.append("l’esposizione indiretta delle cabine candidate" if row["candidates"] else "i collegamenti candidati")
        reason = f"I dati disponibili lasciano da verificare {' e '.join(missing)}."
    elif direct == 1 and indirect == 1:
        reason = "L’esposizione diretta e quella indiretta raggiungono entrambe il valore massimo di 1."
    elif direct and direct >= (indirect or 0):
        reason = f"A determinare il punteggio è l’esposizione diretta ({_value(direct)}), valutata sulla struttura stessa."
    elif indirect:
        reason = f"A determinare il punteggio è l’esposizione indiretta ({_value(indirect)}), dovuta alle cabine candidate."
    else:
        reason = "Nel calcolo dello scenario l’esposizione diretta e quella indiretta valgono entrambe 0."
    return f"Priorità {priority} (intervallo {lower}–{upper}), con peso di criticità {_value(row['criticality'])}. {reason}"


def _edge_text(model, row: dict, edge: dict, proof: dict | None) -> str:
    key = edge["cabin_id"]
    geographical = "area convenzionale GSE" if str(edge.get("method")).startswith("gse") else "prossimità"
    if edge.get("cod_ac") and geographical.startswith("area"):
        geographical += f" {edge['cod_ac']}"
    if geographical == "prossimità" and edge.get("distance_m") is not None:
        geographical += f", {number(edge['distance_m'])} m"
    state = "ipotizzata indisponibile nello scenario" if edge["assumed_unavailable"] else UPSTREAM_LABELS.get(edge["upstream_state"])
    details = f" · {state}" if state else ""
    contribution = _value(edge["contribution"])
    if edge["contribution_upper"] != edge["contribution"]:
        contribution += f" (massimo {_value(edge['contribution_upper'])})"
    target = asset_name(model, row["structure_id"])
    text = f"{asset_name(model, key)} → {target} · collegamento elettrico stimato ({geographical}){details}."
    if edge["contribution"] is None:
        text += " Il contributo della cabina all’esposizione indiretta della struttura è sconosciuto."
    else:
        text += f" Il contributo della cabina all’esposizione indiretta della struttura è {contribution} su 1."
    if len(row["candidates"]) > 1 and edge["contribution"] is not None:
        share = edge["contribution"] / len(row["candidates"])
        text += f" Tra {len(row['candidates'])} candidate, la quota di questa cabina sulla media vale {_value(share)}."
    if proof and edge["upstream_state"] == "isolated":
        boundary = sorted({b for _, b in proof["excluded_boundary"]})
        text += " Dalla cabina nessuna stazione di trasmissione è raggiungibile nel grafo dello scenario."
        if boundary:
            names = ", ".join(asset_name(model, node) for node in boundary)
            text += f" A monte della cabina, il ramo incontra {names}, con indisponibilità ipotizzata nello scenario."
    elif proof and edge["upstream_state"] == "connected" and len(proof["path"]) > 1:
        stations = " → ".join(asset_name(model, node) for node in proof["path"])
        text += f" Il percorso AT a monte della cabina collega {stations}."
    return text


def _direct_exposure(row: dict, snapshot: str | None, records: dict) -> tuple[str, list[str]]:
    direct = row["direct_exposure"]
    refs = [f"ems-feature:{key}" for key in [*direct["flood_feature_ids"], *direct["trace_feature_ids"]]]
    refs += [f"ems-coverage:{snapshot}:{key}" if ":" not in str(key) else f"ems-coverage:{key}"
             for key in direct["coverage_source_ids"]]
    state = EXPOSURE_LABELS[direct["state"]]
    dated = []
    features = [f"ems-feature:{key}" for key in (direct["flood_feature_ids"] or direct["trace_feature_ids"])]
    for key in features:
        if key in records:
            details = records[key]["details"]
            if acquired := details.get("acquisition_at"):
                dated.append(f"{details['snapshot_id']}, {acquired[:10]}")
    if dated:
        state += f" ({' / '.join(dict.fromkeys(dated))})"
    return state, refs


def build_chat_facts(model, active_scenario, result: dict, query_id: str) -> tuple[list[dict], list[dict]]:
    run, rows, args = result["scenario"], result["rows"], result["arguments"]
    tool = result["tool"]
    ranking = result.get("ranking", {})
    budget = result.get("budget") or ranking.get("plan")
    if budget is not None:
        run = {**run, "run_id": f"{run['run_id']}:{query_id}"}
    assets = [key for key in [args.get("asset_id"), args.get("cabin_id"), *args.get("cabin_ids", [])] if key]
    if budget:
        assets.extend(item["cabin_id"] for item in budget["interventions"])
        assets.extend(budget["beneficiary_structure_ids"])
    assets.extend(item["cabin_id"] for item in ranking.get("items", []) if "cabin_id" in item)
    scope = [args["municipality_id"]] if args.get("municipality_id") else []
    codes = [result["cod_ac"]] if result.get("cod_ac") else []
    records = {record["evidence_id"]: record for record in build_evidence(
        model, run, rows, budget, asset_ids=assets, municipality_ids=scope, area_codes=codes,
        include_unavailable=False, include_model=run["mode"] == "predictive",
    )}
    facts = []

    def evidence(ref, label, details, kind="calculation"):
        records[ref] = {"evidence_id": ref, "kind": kind, "label": label, "details": details, "url": None}
        return ref

    def add(text, *refs):
        valid = list(dict.fromkeys(ref for ref in refs if ref in records))
        if not valid:
            raise ValueError("Il fatto è privo di riferimenti verificabili.")
        facts.append({"fact_id": f"F{len(facts) + 1:02d}", "text": text, "evidence_ids": valid, "essential": True})

    run_ref = f"hypothesis:{run['run_id']}"
    tool_ref = evidence(f"tool:{query_id}", "Interrogazione del registro", {
        "tool": tool, "arguments": args, "returned_ids": result["ids"], "matched_ids": result.get("matched_ids"),
        "total": result.get("total"), "scenario_id": result["scenario"]["run_id"], "tool_event_id": result.get("tool_event_id"),
    })
    scenario_refs = [run_ref, f"ems:{run['snapshot_id']}", run["parameters"].get("replay_id")]
    rule = f"rule:{SCORE_VERSION}"
    policy = f"rule:{run['parameters'].get('policy') or model.policy}"
    graph_query = tool in {"structures_at_risk", "explain_chain", "simulate_outage", "top_k_structures"}
    if graph_query:
        for record_code in assets:
            if record_code in model.records:
                scenario_refs.append(f"osm:{record_code}")
        row_notes, row_refs = [], []
        for row in rows:
            key = row["structure_id"]
            direct, direct_refs = _direct_exposure(row, run["snapshot_id"], records)
            edges = row["candidates"]
            summary = f"La struttura {asset_name(model, key)} risulta {direct}. {_priority_reason(row)}"
            if tool == "simulate_outage":
                before = result["baseline_rows"][key]
                effect = evidence(f"outage-effect:{query_id}:{key}", f"Confronto prima e dopo · {key}", {
                    "baseline_run_id": run["parameters"]["baseline_run_id"], "simulated_run_id": run["run_id"],
                    "baseline": before, "simulated": row,
                })
                row_refs.append(effect)
                previous = number(before["priority"]) if before["priority"] is not None else "sconosciuta"
                summary += f" Prima della simulazione la priorità era {previous}" + (" punti." if before["priority"] is not None else ".")
            row_notes.append((summary, row))
            row_refs.extend([f"osm:{key}", f"score:{run['run_id']}:{key}", f"gse:{row.get('cod_ac')}", *direct_refs])
            for edge in edges:
                cabin = edge["cabin_id"]
                row_refs += [f"osm:{cabin}", f"edge:{cabin}:{key}", f"gse:{edge.get('cod_ac')}"]
                _, refs = _direct_exposure(edge, run["snapshot_id"], records)
                row_refs.extend(refs)
                if edge["upstream_state"] in UPSTREAM_LABELS:
                    proof = upstream_evidence(model, result.get("evaluated_scenario", active_scenario), edge, query_id)
                    for item in proof:
                        records.setdefault(item["evidence_id"], item)
                    row_refs.extend(["rule:upstream_isolation_v1", *(item["evidence_id"] for item in proof)])
        params = run["parameters"]
        baseline = (f"replay {params['activation']} al {params['day']}" if params.get("replay_id") else
                    run["snapshot_id"] or (f"alluvione ipotetica a {params['municipality_name']} (raggio {number(params['radius_km'])} km)"
                                          if params.get("hazard") == "flood" else "scenario attivo"))

        def explain_edge(row, edge):
            proof = records.get(f"upstream:{query_id}:{edge['cabin_id']}", {}).get("details")
            return _edge_text(model, row, edge, proof)

        if tool == "explain_chain":
            score, row = row_notes[0]
            edges = row["candidates"]
            add(f"{score} Il calcolo usa {baseline}, politica {rows[0]['policy']} e livello {rows[0]['max_depth']}.",
                tool_ref, *scenario_refs, rule, policy, *row_refs)
            if edges:
                caption = "Cabina candidata unica nei dati disponibili." if len(edges) == 1 else "Cabine candidate collegate alla struttura."
                add(caption + "\n\n" + "\n".join(f"- {explain_edge(row, edge)}" for edge in edges),
                    *scenario_refs, rule, policy, *row_refs)
            else:
                add("Nel grafo non risultano cabine candidate per questa struttura.", tool_ref, policy, *row_refs)
        else:
            if tool == "top_k_structures":
                ranking_ref = evidence(f"ranking:{query_id}", "Calcolo della classifica delle strutture", {
                    **ranking, "order": "Priorità decrescente, peso decrescente, esposizione diretta prima, poi ID OSM",
                })
                summary = (f"Top {ranking['k']} · {ranking['ranked_total']} strutture in classifica, {len(ranking['to_verify'])} da verificare. "
                           "Ordine per priorità decrescente, poi per peso, esposizione diretta e ID OSM.")
                if ranking["tie_cut"]:
                    summary += " Il limite taglia un gruppo di ex aequo."
            elif tool == "simulate_outage":
                ranking_ref = tool_ref
                cabins = ", ".join(asset_name(model, key) for key in args["cabin_ids"])
                summary = f"Fuori servizio simulato di {cabins} sullo scenario {baseline}. Strutture coinvolte: {result['total']}."
                already = sorted(set(args["cabin_ids"]) - set(params["added_cabin_ids"]))
                if already:
                    summary += f" Le cabine {', '.join(already)} erano già ipotizzate indisponibili."
            else:
                ranking_ref = tool_ref
                summary = f"Nello scenario {baseline} risultano {result['total']} strutture corrispondenti alla ricerca."
                if args.get("cabin_id"):
                    summary += f" Collegamenti candidati alla cabina {asset_name(model, args['cabin_id'])}."
                elif args.get("exposure") != "flood_trace":
                    summary += " La ricerca considera le strutture coinvolte con priorità nota."
                if args.get("exposure"):
                    summary += f" La ricerca usa il filtro «{EXPOSURES[args['exposure']]}»."
            categories = args.get("categories") or (["hospital", "nursing_home"] if args.get("healthcare_only") else [])
            if categories:
                summary += f" Categorie incluse: {', '.join(CATEGORY_LABELS[key] for key in categories)}."
            if scope:
                municipality = records.get(f"istat:{scope[0]}", {}).get("label", scope[0]).removeprefix("ISTAT · ")
                summary += f" Comune: {municipality} ({scope[0]})."
            if args.get("province_id"):
                summary += f" Provincia ISTAT {args['province_id']}."
            if result.get("total", len(rows)) > len(rows):
                summary += f" Sono mostrate {len(rows)} strutture."
            add(summary, ranking_ref, tool_ref, *scenario_refs, rule, policy, *(f"istat:{key}" for key in scope))
            if row_notes:
                items = []
                for summary, row in row_notes:
                    edges = row["candidates"]
                    contributing = [edge for edge in edges if edge["contribution"] != 0 or edge["cabin_id"] == args.get("cabin_id")]
                    detail = " ".join(explain_edge(row, edge) for edge in contributing)
                    items.append(f"- {summary} {detail}".rstrip())
                add("Priorità e collegamenti del grafo che spiegano i risultati.\n\n" + "\n".join(items),
                    ranking_ref, *scenario_refs, rule, policy, *row_refs)
    elif budget is not None:
        run_id = run["run_id"]
        budget_ref = f"budget:{run_id}"
        action_refs = [f"budget:{run_id}:{item['cabin_id']}" for item in budget["interventions"]]
        cap = budget["max_interventions"]
        count = len(budget["selected_cabin_ids"])
        selected_count = "un intervento" if count == 1 else f"{count} interventi"
        limit = " e al massimo un intervento" if cap == 1 else f" e al massimo {cap} interventi" if cap is not None else ""
        add(f"Con {euro(budget['budget_eur'])}{limit}, l’ottimizzazione seleziona "
            f"{selected_count} per {euro(budget['spent_eur'])}. "
            f"Restano {euro(budget['remaining_eur'])}.", tool_ref, run_ref, budget_ref, *action_refs)
        add(f"Il piano finanzia interventi sulle cabine. L’indice indiretto aggregato passa da {number(budget['baseline_priority'])} "
            f"a {number(budget['residual_priority'])} punti. Le cabine selezionate producono insieme la maggiore riduzione "
            "stimata sulle strutture a cui sono collegate, entro i vincoli indicati.",
            budget_ref, run_ref, *action_refs)
        selected = [item for item in budget["interventions"] if item["selected"]]
        if selected:
            actions = [f"- {asset_name(model, item['cabin_id'])} · {euro(item['cost_eur'])}, efficacia ipotizzata "
                       f"{number(item['effectiveness'] * 100)}%, riduzione {number(item['priority_reduction'])} punti "
                       f"su {len(item['beneficiary_structure_ids'])} strutture." for item in selected]
            alternatives = sorted((item for item in budget["interventions"] if not item["selected"]),
                                  key=lambda item: (-item["priority_reduction"], item["cabin_id"]))[:3]
            if alternatives:
                actions += ["", "Altre opzioni valutate.", ""]
                for item in alternatives:
                    outcome = ("supera il budget" if item["cost_eur"] > budget["budget_eur"] else
                               "riduzione stimata pari a zero" if not item["priority_reduction"] else "fuori dalla combinazione ottima")
                    actions.append(f"- {asset_name(model, item['cabin_id'])} · {euro(item['cost_eur'])}, "
                                   f"riduzione potenziale {number(item['priority_reduction'])} punti, {outcome}.")
            add("Interventi selezionati.\n\n" + "\n".join(actions), budget_ref, *action_refs,
                *(f"osm:{item['cabin_id']}" for item in [*selected, *alternatives]))
            beneficiary_ids = set(budget["beneficiary_structure_ids"])
            by_structure = {}
            for item in selected:
                for term in item["beneficiary_terms"]:
                    by_structure.setdefault(term["structure_id"], []).append(
                        f"{asset_name(model, item['cabin_id'])} riduce di {number(term['reduction_points'])} punti tramite il collegamento candidato"
                    )
            beneficiaries = []
            for row in budget["structures"]:
                if row["structure_id"] not in beneficiary_ids:
                    continue
                comparison = ("indice indiretto da verificare" if row["baseline_priority"] is None else
                              f"indice indiretto {number(row['baseline_priority'])} → {number(row['residual_priority'])} punti")
                relations = ". ".join(by_structure[row["structure_id"]])
                beneficiaries.append(f"- {asset_name(model, row['structure_id'])} · {comparison}. {relations}.")
            if beneficiaries:
                add("Strutture potenzialmente beneficiarie attraverso le cabine candidate che ricevono l’intervento.\n\n"
                    + "\n".join(beneficiaries), budget_ref, *action_refs,
                    *(f"osm:{key}" for key in budget["beneficiary_structure_ids"]))
    elif tool == "top_k_substations":
        ref = evidence(f"ranking:{query_id}", "Simulazioni a confronto per cabina", ranking)
        summary = (f"Top {args['k']} su {ranking['evaluated_cabins']} cabine valutate. L’impatto misura quanto aumenta "
                   "l’indice di esposizione indiretta delle strutture quando la cabina è ipotizzata fuori servizio.")
        if ranking["tie_cut"]:
            summary += " Il limite taglia un gruppo di ex aequo."
        add(summary, tool_ref, ref, *scenario_refs, rule, policy, "rule:upstream_isolation_v1")
        if ranking["items"]:
            items = []
            for item in ranking["items"]:
                cabin = item["cabin_id"]
                total = item["structures"]
                direct = len(set(model.graph.successors(cabin)) & set(item["structure_ids"]))
                indirect = total - direct
                line = (f"- {asset_name(model, cabin)} · aumento di {number(item['impact'])} punti "
                        f"({number(100 * item['baseline_indirect_load'])} → {number(100 * item['simulated_indirect_load'])}). "
                        f"{direct} strutture hanno la cabina come candidata diretta.")
                if indirect:
                    downstream = ", ".join(asset_name(model, key) for key in item["newly_isolated_primaries"])
                    line += f" Altre {indirect} strutture sono collegate alle cabine che si isolano a valle ({downstream})."
                if item["structures_with_unknown_indirect"]:
                    line += f" L’esposizione indiretta resta sconosciuta per {item['structures_with_unknown_indirect']} strutture."
                items.append(line)
            add("Impatto stimato per le cabine in classifica.\n\n" + "\n".join(items), ref, *scenario_refs,
                *(f"osm:{key}" for key in assets))
    elif tool == "energy_resources":
        area = result["cod_ac"]
        report = model.energy.report if model.energy is not None else {}
        source = evidence(f"cer-area:{area}", f"Ricerca CER nell’elenco GSE · {area}", {
            **report, "filter_field": "Area_Convenzionale", "cod_ac": area, "matched_ids": result["ids"],
        }, kind="gse")
        refs = [evidence(item["cer_id"], item["name"] or item["cer_id"], {**report, **item}, kind="gse")
                for item in result["resources"]]
        count = "una comunità energetica censita" if len(refs) == 1 else f"{len(refs)} comunità energetiche censite"
        add(f"Nell’area convenzionale {area} il GSE censisce {count}.",
            tool_ref, source, f"gse:{area}", *(f"osm:{key}" for key in assets))
        if refs:
            add("Comunità energetiche dell’area.\n\n" + "\n".join(
                f"- {item['name']} · {item['municipality']} ({item['cer_id']})" for item in result["resources"]
            ), source, *refs)
    elif tool == "flood_susceptibility":
        score = result["score"]
        key = score["asset_id"]
        ref = evidence(f"model-score:{key}", f"Punteggio sperimentale · {key}", {
            **score, "file": "model/asset_scores.json", "record_key": f"assets/{key}", "report": "model_report.json",
        }, kind="model")
        add(f"{asset_name(model, key)}. {score['text']}", tool_ref, ref, f"osm:{key}")
    elif tool == "model_summary":
        summary = result["model"]
        ref = evidence(summary["evidence_id"], "Metriche e gate del modello", {
            **summary, "file": "model_report.json", "record_keys": ["evaluation.summary", "gate", "admitted_scorer"],
        }, kind="model")
        add(summary["text"], tool_ref, ref)

    cited = list(dict.fromkeys(ref for fact in facts for ref in fact["evidence_ids"]))
    return facts, [records[key] for key in cited]
