import json
import re
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

from .chat_query import ASSET_ID, local_route, tool_arguments
from .domino import DominoModel, Scenario
from .evidence import build_evidence
from .local_llm import CONNECTIVES, DEFAULT_MODEL, MODEL_REVISION, generate_text, required_facts

AUDIT_LOCK = Lock()


def ask(
    question: str, model: DominoModel, scenario: Scenario, *, municipality_id: str | None = None,
    province_id: str | None = None, structure_id: str | None = None, audit_path: Path | None = None,
    generate: bool = True, run=None, parameters: dict | None = None, budget_eur: int = 1_500_000,
    max_interventions: int | None = None,
) -> dict:
    from .chat_answer import build_chat_facts
    from .tools import ToolContext, call_tool, describe_scenario

    query_id = str(uuid4())
    tool = local_route(question)
    ids = list(dict.fromkeys(match.casefold() for match in ASSET_ID.findall(question)))
    if tool == "explain_chain" and ids and all(
        model.records.get(model.resolve(key), {}).get("category") == "substation" for key in ids
    ):
        tool = "structures_at_risk"
    query = {"municipality_id": municipality_id, "province_id": province_id,
             "structure_id": structure_id, "asset_ids": ids}
    context = ToolContext(model, scenario, run, audit_path, parameters or {}, query_id)
    active = describe_scenario(context)
    if tool is None:
        reply = _clarification("Puoi chiedere delle priorità, delle dipendenze nel grafo, di una simulazione, "
                               "degli interventi, delle CER o del modello di suscettibilità.")
    else:
        try:
            spending = {"budget_eur": budget_eur, "max_interventions": max_interventions}
            args = tool_arguments(tool, question, context, {**query, **spending})
            outcome = call_tool(tool, args, "qwen", context)
        except ValueError as error:
            reply = _clarification(str(error))
        else:
            active = outcome["scenario"]
            facts, evidence = build_chat_facts(model, scenario, outcome, query_id)
            reply = _compose(question, facts, evidence, generate)
            reply.update(records=outcome["rows"], arguments=outcome["arguments"],
                         tool_event_id=outcome.get("tool_event_id"), returned_ids=outcome["ids"])

    reply.update(query_id=query_id, tool=tool, snapshot_id=active["snapshot_id"], scenario_mode=active["mode"])
    if audit_path is not None:
        payload = {key: value for key, value in reply.items() if key != "evidence"}
        payload["question_sha256"] = sha256(question.encode()).hexdigest()
        write_audit(audit_path, "answer", scenario=active, evidence=reply["evidence"], payload=payload)
    return reply


def _clarification(message: str) -> dict:
    return {"answer": message, "summary": message, "evidence": [], "citations": [], "records": [],
            "status": "needs_clarification", "generative": False}


def analyze(
    model: DominoModel | None, scenario: dict, rows: list[dict], budget: dict | None, *,
    question: str = "", audit_path: Path | None = None, generate: bool = True,
    evidence: list[dict] | None = None,
) -> dict:
    if evidence is None:
        evidence = build_evidence(model, scenario, rows, budget)
    facts = retrieve_facts(scenario, rows, budget, evidence, question)
    result = _compose(question or "Spiega lo scenario, le priorità e il budget disponibile.", facts, evidence, generate)
    if audit_path is not None:
        payload = {key: value for key, value in result.items() if key != "evidence"}
        payload["question_sha256"] = sha256(question.encode()).hexdigest()
        write_audit(audit_path, "answer", scenario=scenario, evidence=evidence, payload=payload)
    return result


def _compose(question: str, facts: list[dict], evidence: list[dict], generate: bool) -> dict:
    start = perf_counter()
    generated = {
        "model": DEFAULT_MODEL, "model_revision": MODEL_REVISION, "device": None, "dtype": None,
        "input_tokens": 0, "output_tokens": 0, "generation_ms": 0, "load_ms": 0,
    }
    status = "not_requested"
    required = required_facts(facts)
    chosen = sorted(facts, key=lambda fact: fact["fact_id"] not in required)[:5]
    fallback = "\n".join("{{" + fact["fact_id"] + "}}" for fact in chosen)
    answer, citations = grounded_text(fallback, facts, required)
    if generate:
        try:
            response = generate_text(question, facts)
            answer, citations = grounded_text(response.pop("text"), facts, required)
            generated.update(response)
            status = "generated"
        except (FileNotFoundError, ImportError) as error:
            status = "model_unavailable"
            generated["error"] = str(error)
        except (RuntimeError, ValueError, OSError) as error:
            status = "generation_rejected"
            generated["error"] = str(error)
    return {
        "answer": answer, "summary": facts[0]["text"].splitlines()[0], "evidence": evidence,
        "citations": citations, "facts": facts, "generative": status == "generated", "status": status, **generated,
        "latency_ms": round(1000 * (perf_counter() - start), 2),
    }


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
    replay_id = scenario.get("parameters", {}).get("replay_id")
    direct_ids = {row["structure_id"] for row in rows if row["direct_exposure"]["state"] == "flooded_area"}
    if snapshot and (product := references.get(f"ems:{snapshot}")):
        dates = sorted({item["acquisition_at"][:10] for item in product["details"].get("post_event_sources", []) if item.get("acquisition_at")})
        add(
            f"Nell’area {product['details']['aoi_name']}, {len(direct_ids)} strutture risultano in area allagata osservata "
            f"(Copernicus EMS, {snapshot}, {' / '.join(dates)}).",
            f"ems:{snapshot}", *(key for key in references if key.startswith("ems-feature:")), essential=True,
        )
    elif replay_id and replay_id in references:
        params = scenario["parameters"]
        add(
            f"Il replay cumulativo di {params['activation']} al {params['day']} usa i prodotti acquisiti fino a quel giorno: "
            f"{len(direct_ids)} strutture risultano in area allagata osservata.",
            replay_id, *(key for key in references if key.startswith("ems:") or key.startswith("ems-feature:")), essential=True,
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
            f"La struttura {row.get('name') or structure_id} ha una priorità di "
            f"{number(row['priority'])} punti nello scenario.",
            f"osm:{structure_id}", f"hypothesis:network:{structure_id}", f"istat:{municipality}", run_ref,
            *(ref for ref in source_ids if ref.startswith("rule:")),
            *(f"osm:{edge['cabin_id']}" for edge in row.get("candidates", [])),
            *(f"edge:{edge['cabin_id']}:{structure_id}" for edge in row.get("candidates", [])),
            *([f"gse:{row['cod_ac']}"] if row.get("cod_ac") else []),
        )
        isolated = [edge for edge in row.get("candidates", []) if edge.get("upstream_state") == "isolated"]
        if isolated and len(facts) < 10:
            edge = isolated[0]
            add(
                f"Per {row.get('name') or structure_id} c’è una possibile dipendenza a monte: la cabina candidata "
                f"{edge.get('name') or edge['cabin_id']} risulta isolata nella rete AT ricostruita da OSM.",
                "rule:upstream_isolation_v1", f"osm:{edge['cabin_id']}", f"edge:{edge['cabin_id']}:{structure_id}",
            )
    if re.search(r"modell|suscettibil|\bml\b|machine", question, re.IGNORECASE) and (model_ref := references.get("rule:flood_model_fm1")):
        details = model_ref["details"]
        add(
            f"Il modello sperimentale di suscettibilità ha una ROC-AUC media di {number(details['mean_roc_auc'])} sui blocchi "
            f"tenuti fuori; il punteggio non entra nella priorità.",
            "rule:flood_model_fm1",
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
        first, separator, body = sentence.partition("\n")
        paragraphs.append(f"{first} [{citation}]{separator}{body}")
        citations.append({"number": citation, "fact_id": fact_id, "evidence_ids": fact["evidence_ids"]})
    if not paragraphs:
        raise ValueError("La risposta non contiene fatti verificati.")
    if not required.issubset(seen):
        raise ValueError("La risposta omette un risultato essenziale dello scenario.")
    return "\n\n".join(paragraphs), citations


def write_audit(path: Path, event: str, *, scenario: dict, evidence: list[dict], payload: dict) -> str:
    entry = {
        "event": event, "event_id": str(uuid4()), "timestamp": datetime.now(timezone.utc).isoformat(),
        "scenario": scenario, "evidence": evidence, "result": payload,
    }
    line = json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_LOCK, path.open("a", encoding="utf-8") as audit:
        audit.write(line)
    return entry["event_id"]


def run_tool(tool: str | None, model: DominoModel, scenario: Scenario, query: dict, question: str, *,
             audit_path: Path | None = None, run=None) -> tuple[list[dict], str]:
    from .tools import ToolContext, call_tool

    if tool is None:
        return [], "Consulta gli strumenti disponibili per lo scenario."
    context = ToolContext(model, scenario, run, audit_path)
    try:
        args = tool_arguments(tool, question, context, query)
    except ValueError as error:
        return [], str(error)
    result = call_tool(tool, args, "qwen", context)
    return result["rows"], result["summary"]
