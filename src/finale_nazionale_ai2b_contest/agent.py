import json
import re
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

from .domino import DominoModel, Scenario
from .evidence import build_evidence
from .local_llm import CONNECTIVES, DEFAULT_MODEL, MODEL_REVISION, generate_text, required_facts

ASSET_ID = re.compile(r"\b(?:node|way|relation)/\d+\b", re.IGNORECASE)
HEALTHCARE = {"hospital", "nursing_home"}
AUDIT_LOCK = Lock()


def ask(
    question: str, model: DominoModel, scenario: Scenario, *, municipality_id: str | None = None,
    province_id: str | None = None, structure_id: str | None = None, audit_path: Path | None = None,
    generate: bool = True,
) -> dict:
    tool = local_route(question)
    ids = list(dict.fromkeys(match.casefold() for match in ASSET_ID.findall(question)))
    query = {"municipality_id": municipality_id, "province_id": province_id, "structure_id": structure_id, "asset_ids": ids}
    try:
        rows, summary = run_tool(tool, model, scenario, query, question)
    except ValueError as error:
        rows, summary = [], str(error)
    run = {
        "run_id": str(uuid4()),
        "mode": "what_if" if tool == "simulate_outage" else scenario.mode,
        "snapshot_id": scenario.snapshot_id,
        "unavailable": ids if tool == "simulate_outage" and ids else sorted(scenario.unavailable),
        "parameters": query,
    }
    if tool is not None and rows:
        result = analyze(model, run, rows, None, question=question, generate=generate)
    else:
        result = {"answer": summary, "evidence": [], "status": "no_records", "generative": False}
    result.update(
        query_id=run["run_id"], tool=tool, summary=summary, records=rows, snapshot_id=scenario.snapshot_id,
        scenario_mode=run["mode"],
    )
    if audit_path is not None:
        payload = {key: value for key, value in result.items() if key != "evidence"}
        payload["question_sha256"] = sha256(question.encode()).hexdigest()
        write_audit(audit_path, "answer", scenario=run, evidence=result["evidence"], payload=payload)
    return result


def analyze(
    model: DominoModel | None, scenario: dict, rows: list[dict], budget: dict | None, *,
    question: str = "", audit_path: Path | None = None, generate: bool = True,
    evidence: list[dict] | None = None,
) -> dict:
    start = perf_counter()
    if evidence is None:
        evidence = build_evidence(model, scenario, rows, budget)
    facts = retrieve_facts(scenario, rows, budget, evidence, question)
    generated = {
        "model": DEFAULT_MODEL, "model_revision": MODEL_REVISION,
        "input_tokens": 0, "output_tokens": 0, "generation_ms": 0, "load_ms": 0,
    }
    status = "not_requested"
    fallback = "\n".join("{{" + fact["fact_id"] + "}}" for fact in facts[:5])
    answer, citations = grounded_text(fallback, facts)
    if generate:
        try:
            generated = generate_text(question or "Spiega lo scenario, le priorità e il budget disponibile.", facts)
            answer, citations = grounded_text(generated.pop("text"), facts, required_facts(facts))
            status = "generated"
        except (FileNotFoundError, ImportError) as error:
            status = "model_unavailable"
            generated["error"] = str(error)
        except (RuntimeError, ValueError, OSError) as error:
            status = "generation_rejected"
            generated["error"] = str(error)
    result = {
        "answer": answer, "summary": facts[0]["text"], "evidence": evidence, "citations": citations, "facts": facts,
        "generative": status == "generated", "status": status, **generated,
        "latency_ms": round(1000 * (perf_counter() - start), 2),
    }
    if audit_path is not None:
        payload = {key: value for key, value in result.items() if key != "evidence"}
        payload["question_sha256"] = sha256(question.encode()).hexdigest()
        write_audit(audit_path, "answer", scenario=scenario, evidence=evidence, payload=payload)
    return result


def retrieve_facts(scenario: dict, rows: list[dict], budget: dict | None, evidence: list[dict], question: str) -> list[dict]:
    run_id = scenario["run_id"]
    run_ref = f"hypothesis:{run_id}"
    references = {record["evidence_id"]: record for record in evidence}
    facts = []

    def add(text: str, *evidence_ids: str, essential: bool = False) -> None:
        ids = list(dict.fromkeys(ref for ref in evidence_ids if ref in references))
        if ids:
            facts.append({
                "fact_id": f"F{len(facts) + 1:02d}", "text": text, "evidence_ids": ids, "essential": essential,
            })

    assets = [f"osm:{asset_id}" for asset_id in scenario["unavailable"]]
    source_ids = [
        record["evidence_id"] for record in evidence
        if record["kind"] in {"osm", "hypothesis"} or record["evidence_id"].startswith("rule:")
    ]
    active = {row["structure_id"] for row in rows if row.get("possible_indirect_exposure")}
    add(
        f"L’ipotesi coinvolge {len(scenario['unavailable'])} cabine e {len(active)} strutture con esposizione indiretta.",
        run_ref, *assets, *source_ids, essential=True,
    )
    if budget is not None:
        budget_id = f"budget:{run_id}"
        selected = budget["selected_cabin_ids"]
        interventions = [f"budget:{run_id}:{cabin}" for cabin in selected]
        count = "un intervento" if len(selected) == 1 else f"{len(selected)} interventi"
        add(
            f"Il piano seleziona {count} per {euro(budget['spent_eur'])} "
            f"e interessa {len(budget['beneficiary_structure_ids'])} strutture potenzialmente beneficiarie.",
            budget_id, *interventions, essential=True,
        )
        add(
            f"Il budget residuo è {euro(budget['remaining_eur'])}. "
            f"L’indice indiretto aggregato passa da {number(budget['baseline_priority'])} "
            f"a {number(budget['residual_priority'])}.",
            budget_id, *interventions, *(ref for ref in source_ids if ref.startswith("rule:")),
        )
    snapshot = scenario.get("snapshot_id")
    if snapshot and (product := references.get(f"ems:{snapshot}")):
        direct = len({row["structure_id"] for row in rows if row["direct_exposure"]["state"] == "intersected"})
        add(
            f"L’allagamento mappato da Copernicus nell’area {product['details']['aoi_name']} "
            f"interseca {direct} strutture nello scenario.",
            f"ems:{snapshot}", *(key for key in references if key.startswith("ems-feature:")), essential=True,
        )
    elif scenario["parameters"].get("hazard") == "flood":
        params = scenario["parameters"]
        affected = {row["structure_id"] for row in rows if row["direct_exposure"]["state"] == "simulated_intersection"}
        add(
            f"L’area alluvionale ipotetica centrata nel comune di {params['municipality_name']} "
            f"ha un raggio di {number(params['radius_km'])} km e interseca {len(affected)} strutture sensibili.",
            run_ref, *(f"osm:{key}" for key in sorted(affected)), essential=True,
        )
    elif scenario["mode"] == "synthetic" and (rain := scenario["parameters"].get("rain_mm_48h")) is not None:
        add(f"Il cursore imposta {rain} mm in 48 ore nella rete dimostrativa.", run_ref, essential=True)
    else:
        add("L’indisponibilità delle cabine deriva dalle ipotesi impostate per lo scenario.", run_ref, essential=True)

    if budget is not None:
        for item in budget["interventions"]:
            if item["selected"] and len(facts) < 6:
                cabin = item["cabin_id"]
                label = references.get(f"osm:{cabin}", references.get(f"hypothesis:network:{cabin}", {})).get("label", cabin)
                add(
                    f"L’intervento su {label} ha un costo di {euro(item['cost_eur'])} "
                    f"e un’efficacia ipotizzata del {number(item['effectiveness'] * 100)}%.",
                    f"budget:{run_id}:{cabin}", f"osm:{cabin}", f"hypothesis:network:{cabin}",
                )

    target_ids = set(match.casefold() for match in ASSET_ID.findall(question))
    for row in sorted(rows, key=lambda row: row["structure_id"] not in target_ids):
        if len(facts) >= 10:
            break
        structure_id = row["structure_id"]
        municipality = row.get("municipality_id")
        if row.get("priority") is None:
            continue
        add(
            f"La struttura {row.get('name') or structure_id} ha un indice di priorità indiretta di "
            f"{number(row['priority'])} punti nello scenario.",
            f"osm:{structure_id}", f"hypothesis:network:{structure_id}", f"istat:{municipality}", run_ref,
            *(ref for ref in source_ids if ref.startswith("rule:")),
            *(f"osm:{edge['cabin_id']}" for edge in row.get("candidates", [])),
            *(f"edge:{edge['cabin_id']}:{structure_id}" for edge in row.get("candidates", [])),
        )
    return facts


def number(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def euro(value: int) -> str:
    return f"{value:,}".replace(",", ".") + " €"


def grounded_text(text: str, facts: list[dict], required: set[str] | frozenset[str] = frozenset()) -> tuple[str, list[dict]]:
    phrases = {fact["fact_id"]: fact for fact in facts}
    citations = []
    paragraphs = []
    seen = set()
    pattern = r"(" + "|".join(re.escape(prefix) for prefix in CONNECTIVES) + r")\{\{(F\d\d)\}\}"
    for line in text.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(pattern, line.strip())
        if match is None or match[2] not in phrases or match[2] in seen:
            raise ValueError("La risposta contiene una frase senza un fatto verificato.")
        prefix, fact_id = match.groups()
        seen.add(fact_id)
        fact = phrases[fact_id]
        citation = len(citations) + 1
        sentence = fact["text"]
        if prefix:
            sentence = prefix + sentence[:1].lower() + sentence[1:]
        paragraphs.append(f"{sentence} [{citation}]")
        citations.append({"number": citation, "fact_id": fact_id, "evidence_ids": fact["evidence_ids"]})
    if not paragraphs:
        raise ValueError("La risposta non contiene fatti verificati.")
    if not required.issubset(seen):
        raise ValueError("La risposta omette un risultato essenziale dello scenario.")
    return "\n\n".join(paragraphs), citations


def write_audit(path: Path, event: str, *, scenario: dict, evidence: list[dict], payload: dict) -> None:
    entry = {
        "event": event, "event_id": str(uuid4()), "timestamp": datetime.now(timezone.utc).isoformat(),
        "scenario": scenario, "evidence": evidence, "result": payload,
    }
    line = json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_LOCK, path.open("a", encoding="utf-8") as audit:
        audit.write(line)


def run_tool(tool: str | None, model: DominoModel, scenario: Scenario, query: dict, question: str) -> tuple[list[dict], str]:
    ids = query["asset_ids"]
    if tool == "structures_at_risk":
        area = resolve_municipality(question, model, query["municipality_id"])
        query["municipality_id"] = area
        rows = model.structures_at_risk(area, scenario)
        if area is None and query["province_id"]:
            rows = [row for row in rows if model.records[row["structure_id"]]["province_id"] == query["province_id"]]
        if re.search(r"\b(?:sanitari[eo]|ospedal\w*|rsa)\b", question, re.IGNORECASE):
            rows = [row for row in rows if row["category"] in HEALTHCARE]
        return rows[:10], f"{len(rows)} strutture emergono nello scenario con i dati disponibili. Fino a 10 risultati mostrati."
    if tool == "explain_chain":
        target = ids[0] if ids else query["structure_id"]
        if not target:
            return [], "Seleziona una struttura dal pannello oppure indica il suo ID OSM."
        query["structure_id"] = target
        return [model.explain_chain(target, scenario)], "Catena e fonti per la struttura richiesta."
    if tool == "simulate_outage":
        cabins = ids or sorted(scenario.unavailable)
        if not cabins:
            return [], "Seleziona almeno una cabina oppure indica gli ID OSM delle cabine da simulare."
        rows = model.simulate_outage(cabins, scenario.snapshot_id)
        return rows[:10], f"La simulazione coinvolge {len(rows)} strutture candidate. Fino a 10 risultati mostrati."
    return [], "Puoi chiedere le priorità nello scenario, la catena di una struttura o la simulazione di una cabina."


def resolve_municipality(question: str, model: DominoModel, fallback: str | None) -> str | None:
    text = question.casefold()
    matches = [
        (len(row.name), row.municipality_id)
        for row in model.municipalities[["name", "municipality_id"]].itertuples(index=False)
        if re.search(rf"(?<!\w){re.escape(row.name.casefold())}(?!\w)", text)
        or re.search(rf"(?<!\d){re.escape(row.municipality_id)}(?!\d)", text)
    ]
    if matches:
        return max(matches)[1]
    if re.search(r"\bcomune\s+di\s+\w+", text):
        raise ValueError("Il comune richiesto è fuori dal perimetro regionale o non è riconosciuto.")
    return fallback


def local_route(question: str) -> str | None:
    text = question.casefold()
    if re.search(r"simul|what.if|indisponibil|spegni", text):
        return "simulate_outage"
    if re.search(r"spiega|catena|dipendenz|perché", text):
        return "explain_chain"
    if re.search(r"struttur|rischio|priorit|elenca|esposizion", text):
        return "structures_at_risk"
    return None


