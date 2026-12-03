"""Registro unico dei tool (A1, guida §3.8).

Dashboard, pannello Strumenti e Qwen chiamano i tool da qui: stessa validazione, stesso risultato, stesso audit.
Ogni tool ha uno schema di input da cui il pannello genera il modulo senza codice dedicato.
"""
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from .agent import write_audit
from .budget import InterventionParameters, optimize_budget
from .domino import CRITICALITY, DominoModel, Scenario
from .ranking import top_k_structures, top_k_substations

CHANNELS = ("gui", "tools_panel", "qwen")


@dataclass
class ToolContext:
    model: DominoModel
    scenario: Scenario
    run: object | None = None  # ScenarioRun attivo, se c'è
    audit_path: Path | None = None
    parameters: dict = field(default_factory=dict)  # costi ed efficacia modificati nella dashboard


@dataclass(frozen=True)
class Tool:
    name: str
    function: Callable[[ToolContext, dict], dict]
    schema: dict
    description: str
    label: str


TOOLS: dict[str, Tool] = {}


def register(name: str, label: str, description: str, schema: dict):
    def decorator(function):
        TOOLS[name] = Tool(name, function, schema, description, label)
        return function
    return decorator


def validate(tool: Tool, args: dict, context: ToolContext) -> dict:
    clean = {}
    unknown = set(args) - set(tool.schema)
    if unknown:
        raise ValueError(f"Argomenti non previsti per {tool.name}: {', '.join(sorted(unknown))}")
    for key, spec in tool.schema.items():
        value = args.get(key, spec.get("default"))
        if value is None or value == "" or value == []:
            if spec.get("required"):
                raise ValueError(f"Campo obbligatorio: {spec.get('label', key)}")
            clean[key] = None
            continue
        kind = spec["type"]
        if kind == "enum":
            if value not in spec["options"]:
                raise ValueError(f"Valore non ammesso per {key}: {value}")
        elif kind == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} deve essere un intero.")
            if value < spec.get("min", value) or value > spec.get("max", value):
                raise ValueError(f"{key} fuori dall'intervallo ammesso.")
        elif kind == "bool":
            value = bool(value)
        elif kind in ("structure_id", "substation_id", "asset_id"):
            value = context.model.resolve(str(value).strip())
            record = context.model.records.get(value)
            category = (record or {}).get("category")
            if record is None or (kind == "structure_id" and category not in CRITICALITY) or (
                    kind == "substation_id" and category != "substation"):
                raise ValueError(f"ID non valido per {key}: {value}")
        elif kind == "substation_list":
            value = [context.model.resolve(str(item).strip()) for item in value]
            invalid = [item for item in value if context.model.records.get(item, {}).get("category") != "substation"]
            if invalid:
                raise ValueError(f"ID cabina non validi: {', '.join(invalid)}")
        elif kind == "municipality_id":
            if value not in set(context.model.municipalities["municipality_id"]):
                raise ValueError(f"Codice comunale sconosciuto: {value}")
        clean[key] = value
    return clean


def call_tool(name: str, args: dict, channel: str, context: ToolContext) -> dict:
    if channel not in CHANNELS:
        raise ValueError(f"Canale sconosciuto: {channel}")
    tool = TOOLS.get(name)
    if tool is None:
        raise ValueError(f"Tool sconosciuto: {name}")
    start = perf_counter()
    clean = validate(tool, args or {}, context)
    result = tool.function(context, clean)
    latency = round(1000 * (perf_counter() - start), 2)
    result = {"tool": name, "arguments": clean, "rows": [], "ids": [], **result}
    if context.audit_path is not None:
        scenario = context.run.as_dict() if context.run is not None and hasattr(context.run, "as_dict") else {
            "run_id": context.scenario.label, "mode": context.scenario.mode, "snapshot_id": context.scenario.snapshot_id,
            "unavailable": sorted(context.scenario.unavailable), "parameters": {},
        }
        write_audit(context.audit_path, "tool", scenario=scenario, evidence=[], payload={
            "tool": name, "channel": channel, "arguments": clean, "returned_ids": result["ids"], "latency_ms": latency,
        })
    result["latency_ms"] = latency
    return result


def _rows(context: ToolContext, rows: list[dict], summary: str) -> dict:
    return {"rows": rows, "ids": [row["structure_id"] for row in rows], "summary": summary}


@register("structures_at_risk", "Strutture coinvolte", "Strutture con priorità nota nello scenario attivo, in ordine di priorità.", {
    "municipality_id": {"type": "municipality_id", "label": "Comune (codice ISTAT)"},
    "province_id": {"type": "str", "label": "Provincia (codice ISTAT a 3 cifre)"},
    "healthcare_only": {"type": "bool", "label": "Solo ospedali e RSA", "default": False},
    "limit": {"type": "int", "label": "Numero massimo", "default": 10, "min": 1, "max": 200},
})
def _structures_at_risk(context: ToolContext, args: dict) -> dict:
    model = context.model
    rows = model.structures_at_risk(args["municipality_id"], context.scenario)
    if args["municipality_id"] is None and args["province_id"]:
        rows = [row for row in rows if model.records[row["structure_id"]].get("province_id") == args["province_id"]]
    if args["healthcare_only"]:
        rows = [row for row in rows if row["category"] in ("hospital", "nursing_home")]
    total = len(rows)
    rows = rows[:args["limit"]]
    return {**_rows(context, rows, f"{total} strutture emergono nello scenario con i dati disponibili. Fino a {args['limit']} risultati mostrati."), "total": total}


@register("explain_chain", "Priorità di una struttura", "Catena struttura → cabine candidate → rete AT, con formula, fonti e stati.", {
    "structure_id": {"type": "structure_id", "label": "Struttura (ID OSM, anche alias)", "required": True},
})
def _explain_chain(context: ToolContext, args: dict) -> dict:
    row = context.model.explain_chain(args["structure_id"], context.scenario)
    return _rows(context, [row], "Catena e fonti per la struttura richiesta.")


@register("simulate_outage", "Simula fuori servizio", "Ipotizza indisponibili le cabine indicate e mostra le strutture coinvolte (anche a monte).", {
    "cabin_ids": {"type": "substation_list", "label": "Cabine (ID OSM)", "required": True},
    "limit": {"type": "int", "label": "Numero massimo", "default": 10, "min": 1, "max": 200},
})
def _simulate_outage(context: ToolContext, args: dict) -> dict:
    rows = context.model.simulate_outage(args["cabin_ids"], context.scenario.snapshot_id)
    total = len(rows)
    return {**_rows(context, rows[:args["limit"]], f"La simulazione coinvolge {total} strutture candidate. Fino a {args['limit']} risultati mostrati."), "total": total}


@register("top_k_structures", "Top-K strutture", "Le K strutture con priorità più alta; ex aequo dichiarati, sconosciute a parte.", {
    "k": {"type": "int", "label": "K", "default": 10, "min": 1, "max": 200},
})
def _top_k_structures(context: ToolContext, args: dict) -> dict:
    rows = list(context.run.rows) + list(getattr(context.run, "to_verify", ())) if context.run is not None else \
        context.model.structures_at_risk(None, context.scenario)
    ranking = top_k_structures(rows, args["k"])
    by_id = {row["structure_id"]: row for row in rows}
    chosen = [by_id[item["structure_id"]] for item in ranking["items"]]
    summary = f"Top-{args['k']} su {ranking['ranked_total']} strutture con priorità nota; {len(ranking['to_verify'])} da verificare."
    if ranking["tie_cut"]:
        summary += " K taglia un gruppo di ex aequo."
    return {**_rows(context, chosen, summary), "ranking": ranking}


@register("top_k_substations", "Top-K cabine", "Cabine in ordine di impatto se diventassero indisponibili, oppure i K interventi ottimi nel budget.", {
    "k": {"type": "int", "label": "K", "default": 5, "min": 1, "max": 50},
    "method": {"type": "enum", "label": "Metodo", "options": ["impact", "interventions"], "default": "interventions"},
    "budget_eur": {"type": "int", "label": "Budget (€), solo per «interventions»", "default": 1_500_000, "min": 0, "max": 10**10},
})
def _top_k_substations(context: ToolContext, args: dict) -> dict:
    rows = list(context.run.rows) if context.run is not None else None
    result = top_k_substations(context.model, context.scenario, args["k"], method=args["method"],
                               budget_eur=args["budget_eur"], parameters=context.parameters, rows=rows)
    ids = result.get("selected_cabin_ids") or [item["cabin_id"] for item in result.get("items", [])]
    return {"summary": f"{len(ids)} cabine selezionate con il metodo {args['method']}.", "ids": ids, "ranking": result}


@register("optimize_budget", "Budget ottimo", "Combinazione ottima di interventi sulle cabine indisponibili entro il budget (MILP esatto).", {
    "budget_eur": {"type": "int", "label": "Budget (€)", "default": 1_500_000, "min": 0, "max": 10**10, "required": True},
    "max_interventions": {"type": "int", "label": "Al massimo K interventi", "min": 0, "max": 100},
})
def _optimize_budget(context: ToolContext, args: dict) -> dict:
    rows = list(context.run.rows) if context.run is not None else context.model.structures_at_risk(None, context.scenario)
    parameters = {key: value if isinstance(value, InterventionParameters) else InterventionParameters(**value)
                  for key, value in (context.parameters or {}).items()}
    plan = optimize_budget(rows, args["budget_eur"], unavailable_cabins=context.scenario.unavailable,
                           parameters=parameters, max_interventions=args["max_interventions"])
    from .agent import euro

    return {"summary": f"Il piano seleziona {len(plan['selected_cabin_ids'])} interventi per {euro(plan['spent_eur'])} "
                       f"e interessa {len(plan['beneficiary_structure_ids'])} strutture potenzialmente beneficiarie.",
            "ids": plan["selected_cabin_ids"], "budget": plan}


@register("energy_resources", "Risorse energetiche (CER)", "CER GSE dell'area convenzionale: risorse da verificare, non cambiano la priorità.", {
    "asset_id": {"type": "asset_id", "label": "Struttura o cabina (ID OSM)"},
    "cod_ac": {"type": "str", "label": "Area convenzionale GSE (COD_AC)"},
})
def _energy_resources(context: ToolContext, args: dict) -> dict:
    code = args["cod_ac"] or (context.model.records.get(args["asset_id"], {}).get("cod_ac") if args["asset_id"] else None)
    if not code:
        raise ValueError("Indica una struttura o un codice di area convenzionale GSE.")
    items = context.model.energy.for_area(code) if context.model.energy else []
    return {"summary": f"{len(items)} CER nell'area {code}: risorse da verificare, non entrano nella priorità.",
            "ids": [item["cer_id"] for item in items], "resources": items, "cod_ac": code}


@register("flood_susceptibility", "Suscettibilità (modello ML)", "Punteggio sperimentale di suscettibilità all'allagamento per un elemento (non è una probabilità).", {
    "asset_id": {"type": "asset_id", "label": "Struttura o cabina (ID OSM)", "required": True},
})
def _flood_susceptibility(context: ToolContext, args: dict) -> dict:
    from .flood_model.scoring import asset_score

    score = asset_score(context.model.data_dir, args["asset_id"])
    return {"summary": score["text"], "ids": [args["asset_id"]], "score": score}


@register("model_summary", "Sintesi del modello ML", "Metriche sui blocchi tenuti fuori, confronto con le baseline ed esito del gate.", {})
def _model_summary(context: ToolContext, args: dict) -> dict:
    from .flood_model.scoring import model_summary

    summary = model_summary(context.model.data_dir)
    return {"summary": summary["text"], "ids": [], "model": summary}
