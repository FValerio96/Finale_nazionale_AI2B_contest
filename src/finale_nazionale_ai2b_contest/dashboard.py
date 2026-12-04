import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from math import isfinite
from pathlib import Path

import pandas as pd
import streamlit as st
from shapely.geometry import Point, shape
from streamlit_folium import st_folium

from .agent import ask, grounded_text, write_audit
from .evidence import build_evidence, describe_reference
from .budget import InterventionParameters, optimize_budget
from .dashboard_map import (
    RESCUE_SITE_ID, RESCUE_SITE_LATLON, RESCUE_SITE_NAME, RESCUE_SOURCE,
    MapSelection, asset_label, asset_name, connection_method, flood_center_marker, map_selection, regional_map,
)
from .domino import CRITICALITY, DominoModel
from .exposure import replay_days
from .prepare import REGION_SLUG
from .scenarios import HISTORICAL_DEMO, flood_what_if_run, historical_run, replay_run
from .tools import TOOLS, ToolContext, call_tool

DATA = Path("data")
PROCESSED = DATA / "processed" / REGION_SLUG
AUDIT = PROCESSED / "audit.jsonl"
MODES = {"Storico": "historical", "What-if": "what_if"}
CONSELICE_DEMO = "conselice-20"
CONSELICE_WHAT_IF = "conselice-what-if"
CONSELICE_BUDGET = "conselice-budget"
CONSELICE_WHAT_IF_DEMOS = {CONSELICE_WHAT_IF, CONSELICE_BUDGET}
CONSELICE_HOSPITAL = "way/101521116"
CONSELICE_CABIN = "way/363693691"
PROVINCES = dict(zip(["033", "034", "035", "036", "037", "038", "039", "040", "099"], [
    "Piacenza", "Parma", "Reggio Emilia", "Modena", "Bologna", "Ferrara", "Ravenna", "Forlì-Cesena", "Rimini",
], strict=True))
# Vocabolario obbligatorio della guida (§ «Come usare questa guida»).
EXPOSURE = {
    "flooded_area": "In area allagata osservata (EMS)", "flood_trace": "In traccia di allagamento osservata",
    "not_detected": "Non intersecata nella copertura EMS analizzata", "unknown": "Dato sconosciuto: fuori copertura EMS",
    "simulated_intersection": "Interseca l’area alluvionale simulata", "outside_simulated_area": "Fuori dal perimetro simulato",
}
FLAGS = {
    "direct": "Esposizione diretta", "indirect_possible": "Possibile esposizione indiretta",
    "upstream_possible": "Possibile dipendenza a monte", "to_verify": "Dati da verificare",
}
FLAG_LABELS = {**FLAGS, "indirect_robust": "Esposizione indiretta robusta"}
POLICIES = {"gse_rule_v1": "Area convenzionale GSE", "proximity_v1": "Prossimità (5 km)"}
STRUCTURE_TYPES = {"hospital": "Ospedali", "nursing_home": "RSA", "school": "Scuole"}
VISIBLE_TOOLS = ("structures_at_risk", "explain_chain", "top_k_structures", "top_k_substations")


@st.cache_resource(show_spinner="Caricamento dei dati regionali…")
def load_model(data_dir: Path, version: tuple[int, ...]) -> DominoModel:
    return DominoModel(data_dir)


@st.cache_resource
def qwen_executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="domino-qwen")


def product_label(model: DominoModel, snapshot_id: str) -> str:
    product = model.products[snapshot_id]
    dates = sorted({item["acquisition_at"][:10] for item in product["post_event_sources"] if item["acquisition_at"]})
    return f"{product['aoi_name']} · {' / '.join(dates)} · {snapshot_id}"


def flood_center(commune: str, geometry) -> tuple[float, float]:
    selected = st.session_state.get(f"flood-center:{commune}")
    if selected is not None:
        return selected
    origin = geometry.representative_point()
    return origin.x, origin.y


def select_flood_center(map_key: str, model: DominoModel) -> bool:
    click = st.session_state.get(map_key, {}).get("last_clicked")
    if not click:
        return False
    lon, lat = click["lng"], click["lat"]
    event = (map_key, lon, lat)
    if event == st.session_state.get("flood-last-click"):
        return False
    st.session_state["flood-last-click"] = event
    if not (isfinite(lon) and isfinite(lat)):
        return True
    municipalities = model.municipalities
    containing = municipalities.loc[municipalities.geometry.covers(Point(lon, lat))]
    if containing.empty:
        st.session_state["flood-center-warning"] = "Scegli un punto dentro l’Emilia-Romagna."
        return True
    chosen = containing.sort_values("municipality_id").iloc[0]
    province = chosen["province_id"] if st.session_state.get("province:what_if") is not None else None
    commune = chosen["municipality_id"]
    st.session_state["province:what_if"] = province
    st.session_state[f"flood-commune:{province}"] = commune
    st.session_state[f"flood-center:{commune}"] = (lon, lat)
    st.session_state.pop("flood-center-warning", None)
    return True


def select_map_element(map_key: str, focus_key: str, rescue_key: str, model: DominoModel, *, what_if: bool) -> None:
    data = st.session_state.get(map_key, {})
    if what_if and select_flood_center(map_key, model):
        return
    tooltip = data.get("last_object_clicked_tooltip") or ""
    clicked = tooltip.rsplit(" · ", 1)[-1].strip()
    click_event = (map_key, data.get("last_object_clicked_count"))
    if st.session_state.get(f"map-last-selection:{focus_key}") == click_event:
        return
    st.session_state[f"map-last-selection:{focus_key}"] = click_event
    if clicked == RESCUE_SITE_ID:
        st.session_state[rescue_key] = True
    elif clicked in model.records:
        st.session_state[rescue_key] = False
        st.session_state[focus_key] = clicked


def search_map_asset(model: DominoModel, focus_key: str, rescue_key: str) -> str | None:
    municipalities = model.municipalities.set_index("municipality_id")["name"].to_dict()
    options = {
        key: " · ".join(filter(None, (asset_label(model, key), municipalities.get(record.get("municipality_id")),
                                      *record.get("aliases", []))))
        for key, record in model.records.items()
        if record["category"] in CRITICALITY or record["category"] == "substation"
    }
    return st.selectbox("Cerca una struttura o una cabina", sorted(options, key=lambda key: options[key].casefold()),
                        index=None, format_func=options.get, key=focus_key, placeholder="Cerca per nome, comune o ID OSM",
                        on_change=lambda: st.session_state.update({rescue_key: False}))


def show_map_connections(model: DominoModel, selection: MapSelection) -> None:
    cabin = model.records[selection.asset_id]["category"] == "substation"
    if not cabin:
        st.metric(
            "Punti di priorità",
            "Da verificare" if selection.priority is None else points(selection.priority),
            help="Punteggio da 0 a 100 nello scenario attivo, basato su esposizione diretta, esposizione indiretta e criticità della struttura.",
        )
    with st.expander(f"Collegamenti · {asset_label(model, selection.asset_id)}", expanded=True):
        if selection.candidate_links:
            column, key = ("Struttura", "structure_id") if cabin else ("Cabina candidata", "cabin_id")
            rows = [{
                column: asset_label(model, edge[key]),
                "Collegamento stimato": connection_method(edge),
                "Distanza in linea d’aria (m)": edge.get("distance_m"),
            } for edge in selection.candidate_links]
            st.dataframe(rows, hide_index=True, height=36 + 35 * min(len(rows), 6))
        else:
            st.caption("Nessuna struttura associata a questa cabina nel grafo." if cabin else "Nessuna cabina candidata nel grafo.")

        if cabin and selection.grid_links:
            rows = [{
                "Cabina collegata nella rete AT OSM": asset_label(model, target),
                "Tensione massima (kV)": link["max_voltage_v"] / 1_000 if link.get("max_voltage_v") is not None else None,
            } for _, target, link in selection.grid_links]
            st.dataframe(rows, hide_index=True, height=36 + 35 * min(len(rows), 6))
        elif cabin:
            st.caption("Nessun collegamento diretto nella rete AT ricostruita da OSM.")


def model_options(model: DominoModel) -> DominoModel:
    """Politica del collegamento e livello 2: le stesse scelte della sensibilità nella scheda."""
    with st.expander("Ipotesi del collegamento elettrico", expanded=False):
        one, two = st.columns(2)
        policy = one.radio("Collegamento struttura → cabina", list(POLICIES), format_func=POLICIES.get, horizontal=True, key="policy")
        level_two = two.toggle("Livello 2: cabina → rete AT → stazione", value=True, key="level-two",
                               help="Propagazione solo verso monte, mai da struttura a struttura.")
        st.caption("Collegamento elettrico stimato: le candidate non sono collegamenti verificati dal distributore.")
    return model.with_options(policy=policy, max_depth=2 if level_two else 1)


def scenario_controls(model: DominoModel, mode: str):
    communes = model.municipalities
    if mode == "historical":
        view, event, acquisition = st.columns([1, 1, 1.35])
        filters = st.expander("Filtri geografici e tracce di piena")
        one, two, traces = filters.columns([1, 1, 1])
    else:
        one, two = st.columns(2)
    province_label = "Provincia in mappa" if mode == "historical" else "Provincia dello scenario"
    province = one.selectbox(province_label, [None, *PROVINCES], format_func=lambda key: PROVINCES.get(key, "Tutta l’Emilia-Romagna"), key=f"province:{mode}")
    area = communes.loc[communes["province_id"].eq(province)] if province else communes
    names = area.set_index("municipality_id")["name"].to_dict()
    signature = (model.policy, model.max_depth)
    mode_key = f"run:{mode}:{signature}"

    if mode == "historical":
        commune = two.selectbox("Comune in mappa", [None, *sorted(names, key=names.get)], format_func=lambda key: names.get(key, "Tutti i comuni"), key=f"commune:{mode}:{province}")
        scope_ids = {commune} if commune else set(names)
        if not model.products:
            st.info("Replay disponibile dopo l’acquisizione dei prodotti Copernicus.")
            return None, scope_ids, False
        kind = view.selectbox("Vista storica", ["Replay cumulativo", "Singolo prodotto"], key="history-kind")
        include = traces.toggle("Includi tracce di allagamento", value=False, key="include-trace",
                                help="Le tracce restano etichettate a parte.")
        if kind == "Singolo prodotto":
            products = sorted(model.products, key=lambda key: product_label(model, key))
            default = products.index(HISTORICAL_DEMO) if HISTORICAL_DEMO in products else 0
            selected = event.selectbox("Evento e acquisizione Copernicus", products, index=default, format_func=lambda key: product_label(model, key))
            request = ("product", selected, include)
            build = lambda: historical_run(model, selected, include_flood_trace=include)  # noqa: E731
        else:
            activations = sorted({key.split("-")[0] for key in model.products}, reverse=True)
            activation = event.selectbox("Attivazione Copernicus", activations, key="replay-activation")
            days = replay_days(model.exposure_doc, activation)
            default_day = max(0, len(days) - 2)
            if st.query_params.get("demo") == CONSELICE_DEMO and "2023-05-20" in days:
                default_day = days.index("2023-05-20")
            day = acquisition.selectbox("Giorno del replay cumulativo", days, index=default_day,
                                        key=f"replay-day:{activation}", format_func=lambda d: f"{d[8:10]}/{d[5:7]}/{d[:4]}")
            request = ("replay", activation, day, include)
            build = lambda: replay_run(model, activation, day, include_flood_trace=include)  # noqa: E731
        applied = st.session_state.get(f"{mode_key}:request") != request
        if applied:
            st.session_state[mode_key] = build()
            st.session_state[f"{mode_key}:request"] = request
        return st.session_state[mode_key], scope_ids, applied

    options = sorted(names, key=names.get)
    default = options.index("039008") if "039008" in options else 0
    commune = two.selectbox("Comune dello scenario", options, index=default, format_func=names.get, key=f"flood-commune:{province}")
    geometry = area.loc[area["municipality_id"].eq(commune)].geometry.iloc[0]
    center = flood_center(commune, geometry)
    st.subheader("Alluvione ipotetica")
    default_radius = 1.5 if st.query_params.get("demo") in CONSELICE_WHAT_IF_DEMOS else 2.5
    radius = st.slider("Raggio dell’area alluvionale", 0.25, 20.0, default_radius, step=0.25, format="%.2f km")
    st.write("Clicca sulla mappa per spostare il centro e aggiornare subito l’area simulata.")
    if warning := st.session_state.get("flood-center-warning"):
        st.warning(warning)
    st.caption("Il perimetro è uno scenario geometrico esplorativo. Le cabine OSM che lo intersecano sono ipotizzate indisponibili.")
    run = st.session_state.get(mode_key)
    inputs = run.inputs if run else {}
    applied = (inputs.get("municipality_id"), inputs.get("radius_km"), inputs.get("center_lon_lat")) != (
        commune, radius, list(center),
    )
    if applied:
        run = flood_what_if_run(model, commune, radius, center=center)
        st.session_state[mode_key] = run
    st.caption(f"Scenario attivo · {run.inputs['municipality_name']} · raggio {run.inputs['radius_km']:g} km")
    return run, {commune}, applied


def euro(amount) -> str:
    return f"€ {amount:,.0f}".replace(",", ".")


def points(value) -> str:
    if value is None:
        return "sconosciuta"
    return f"{value:,.2f}".replace(",", " ").replace(".", ",")


def budget_panel(model, run, *, demo: bool = False):
    st.subheader("Budget di prevenzione")
    if demo:
        st.caption("Prova a passare da 1 a 2 milioni di euro. Confronta gli interventi finanziati e l’indice indiretto residuo.")
    overrides = st.session_state.setdefault(f"costs:{run.mode}", {})
    parameters = {key: overrides[key] for key in run.unavailable if key in overrides}
    default_budget = 1_000_000 if demo else 1_500_000
    budget_key = f"budget:{run.mode}"
    maximum = max(10_000_000, st.session_state.get(budget_key, 0), sum(parameters.get(key, InterventionParameters()).cost_eur for key in run.unavailable))
    left, right = st.columns([3, 1])
    amount = left.slider("Budget disponibile", 0, maximum, default_budget, step=50_000, format="€ %d", key=budget_key)
    k_limit = right.number_input("Al massimo K interventi (0 = nessun limite)", 0, 50, 0, key=f"k-interventions:{run.mode}")
    if run.unavailable:
        with st.expander("Modifica costi ed efficacia"):
            cabin = st.selectbox("Intervento sulla cabina", sorted(run.unavailable), format_func=lambda key: asset_label(model, key), key=f"edit-action:{run.scenario_id}")
            current = parameters.get(cabin, InterventionParameters())
            with st.form(f"parameters:{run.scenario_id}:{cabin}"):
                costs, effects = st.columns(2)
                cost = costs.number_input("Costo stimato (€)", min_value=1, value=current.cost_eur, step=10_000)
                efficacy = effects.slider("Riduzione ipotizzata (%)", 0, 100, int(round(100 * current.effectiveness)))
                source = st.text_input("Fonte di costo, se disponibile", max_chars=180)
                if st.form_submit_button("Applica parametri"):
                    overrides[cabin] = InterventionParameters(
                        cost_eur=int(cost), effectiveness=efficacy / 100,
                        cost_source=source.strip() or f"hypothesis:{run.scenario_id}:{cabin}",
                        cost_basis="user_estimate" if source.strip() else "hypothesis",
                        effectiveness_source=f"hypothesis:{run.scenario_id}:{cabin}",
                    )
                    parameters[cabin] = overrides[cabin]

    budget = optimize_budget(run.rows, int(amount), unavailable_cabins=run.unavailable, parameters=parameters,
                             max_interventions=int(k_limit) or None)
    spent, residual, selected, benefited = st.columns(4)
    spent.metric("Spesa stimata", euro(budget["spent_eur"]))
    residual.metric("Budget residuo", euro(budget["remaining_eur"]))
    selected.metric("Interventi selezionati", len(budget["selected_cabin_ids"]))
    benefited.metric("Strutture potenzialmente beneficiarie", len(budget["beneficiary_structure_ids"]))
    st.write(f"**Indice indiretto aggregato** · Prima **{points(budget['baseline_priority'])}** · Dopo **{points(budget['residual_priority'])}** punti")
    caption = "Benefici parziali stimati sulla continuità del servizio. Le intersezioni con l’allagamento restano quelle dello scenario."
    if k_limit:
        caption += f" Top-{int(k_limit)} delle cabine: ottimo esatto con il vincolo «al massimo {int(k_limit)} interventi»."
    st.caption(caption)
    if budget["interventions"]:
        with st.expander("Interventi e stime", expanded=True):
            st.dataframe([{
                "Cabina": asset_name(model, row["cabin_id"]), "Costo": euro(row["cost_eur"]),
                "Efficacia": f"{row['effectiveness']:.0%}",
                "Esito": "Finanziato" if row["selected"] else "Fuori budget" if row["cost_eur"] > amount else "Nessun beneficio stimato" if not row["priority_reduction"] else "Fuori dalla combinazione scelta",
                "Riduzione stimata (punti)": row["priority_reduction"],
                "Fonte del costo": row["cost_source"] if row["cost_basis"] != "hypothesis" else "Ipotesi modificabile",
            } for row in budget["interventions"]], hide_index=True)
    return budget, {key: asdict(value) for key, value in parameters.items()}


def show_sources(evidence: list[dict], citations: list[dict], key: str = "sources") -> None:
    if not evidence:
        return
    cited = {}
    for citation in citations:
        for ref in citation["evidence_ids"]:
            cited.setdefault(ref, []).append(str(citation["number"]))
    rows = []
    important = ("score:", "edge:", "ems-feature:", "upstream:", "outage-effect:", "budget:", "gse:", "cer:", "model-score:")
    for source in sorted(evidence, key=lambda record: not record["evidence_id"].startswith(important)):
        ref = source["evidence_id"]
        where, meaning = describe_reference(source)
        rows.append({"Citazione": ", ".join(cited.get(ref, [])), "Dato": source["label"],
                     "Dove si trova": where, "Cosa indica": meaning, "Link": source["url"]})
    columns = ["Citazione", "Dato", "Dove si trova", "Cosa indica", "Link"] if cited else [
        "Dato", "Dove si trova", "Cosa indica", "Link",
    ]
    with st.expander("Fonti citate" if cited else "Fonti del risultato"):
        st.dataframe(
            rows, key=key, column_order=columns, hide_index=True, width="stretch",
            height=36 + 35 * min(len(rows), 6),
            column_config={"Link": st.column_config.LinkColumn("Fonte", display_text="Apri")},
        )


def show_chat(model, run, budget, parameters, focus_id, municipality_id, province_id) -> None:
    st.subheader("Chat con Qwen")
    st.caption("Puoi citare un nome o un ID OSM, oppure selezionare un elemento sulla mappa.")
    if focus_id:
        st.caption(f"Elemento selezionato · {asset_label(model, focus_id)}")
    history_key = f"qwen-chat:{run.mode}"
    state = st.session_state.get(history_key)
    if state is None or state["run_id"] != run.scenario_id:
        state = {"run_id": run.scenario_id, "messages": [], "pending": None}
        st.session_state[history_key] = state

    @st.fragment(run_every=2)
    def render_chat() -> None:
        pending = state["pending"]
        if pending is not None and pending.done():
            try:
                state["messages"][-1]["reply"] = pending.result()
            except Exception:
                state["messages"][-1]["error"] = "La richiesta non è stata completata. Riprova."
            state["pending"] = None

        for index, message in enumerate(state["messages"]):
            with st.chat_message("user"):
                st.text(message["question"])
            with st.chat_message("assistant"):
                if "error" in message:
                    st.error(message["error"])
                elif "reply" not in message:
                    st.info("Qwen sta preparando la risposta…")
                else:
                    reply = message["reply"]
                    if reply["generative"]:
                        device = reply.get("device") or "dispositivo sconosciuto"
                        reason = " · memoria GPU insufficiente" if reply.get("device_fallback") else ""
                        st.caption(f"Qwen in locale · {device}{reason}")
                    elif reply.get("facts"):
                        st.caption("Risposta dai calcoli verificati")
                        if reply.get("error"):
                            st.caption(reply["error"])
                    st.markdown(reply["answer"])
                    show_sources(reply["evidence"], reply["citations"], key=f"{history_key}:{index}")

        question = st.chat_input(
            "Perché questa struttura è prioritaria? Che cosa succede se una cabina va fuori servizio?", max_chars=500,
            key=f"{history_key}:input", disabled=state["pending"] is not None,
        )
        if question and question.strip():
            question = question.strip()
            previous = state["messages"][-1].get("reply", {}) if state["messages"] else {}
            previous_target = previous.get("returned_ids", [])
            focus = focus_id
            if focus is None and previous.get("tool") == "explain_chain" and len(previous_target) == 1:
                focus = previous_target[0]
            state["messages"].append({"question": question})
            state["pending"] = qwen_executor().submit(
                ask, question, model, run_scenario(model, run), run=run, audit_path=AUDIT,
                structure_id=focus, municipality_id=municipality_id, province_id=province_id,
                parameters=parameters, budget_eur=budget["budget_eur"],
                max_interventions=budget["max_interventions"],
            )
            st.rerun()

    render_chat()


def structure_table(model, rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Struttura": asset_label(model, row["structure_id"]),
        "Priorità": row["priority"],
        "Intervallo": f"{points(row['priority_lower'])} – {points(row['priority_upper'])}",
        "Allagamento osservato": EXPOSURE.get(row["direct_exposure"]["state"], row["direct_exposure"]["state"]),
        "Filtri": ", ".join(FLAG_LABELS.get(key, key) for key, value in row["flags"].items() if value) or "—",
        "Problemi dei dati": ", ".join(row["data_issues"]) or "—",
    } for row in rows])


def run_scenario(model, run):
    """Lo `Scenario` del run attivo, ricostruito con la politica e il livello scelti, per sensibilità e strumenti."""
    if run.scenario is not None:
        return run.scenario
    if run.inputs.get("replay_id"):
        return model.scenario(None, replay=(run.inputs["activation"], run.inputs["day"]),
                              include_flood_trace=run.inputs["include_flood_trace"])
    if run.mode == "historical":
        return model.scenario(run.snapshot_id, include_flood_trace=run.inputs.get("include_flood_trace", False))
    from .domino import Scenario

    return Scenario(None, run.unavailable, run.mode)


def tools_tab(model, run, parameters) -> None:
    st.subheader("Strumenti")
    name = st.selectbox("Tool", VISIBLE_TOOLS, format_func=lambda key: TOOLS[key].label, key="tool-name")
    tool = TOOLS[name]
    st.caption(tool.description)
    with st.form(f"tool-form:{name}"):
        args = {}
        for key, spec in tool.schema.items():
            label = spec.get("label", key)
            kind = spec["type"]
            if kind == "enum":
                options = spec["options"]
                default = spec.get("default")
                args[key] = st.selectbox(label, options, index=options.index(default) if default in options else None)
            elif kind == "int":
                number = st.number_input(label, spec.get("min", 0), spec.get("max", 10**10), value=spec.get("default"))
                args[key] = int(number) if number is not None else None
            elif kind == "bool":
                args[key] = st.checkbox(label, value=spec.get("default", False))
            elif kind == "categories":
                args[key] = st.multiselect(label, list(CRITICALITY), format_func=STRUCTURE_TYPES.get)
            elif kind == "municipality_id":
                options = model.municipalities.set_index("municipality_id")["name"].to_dict()
                args[key] = st.selectbox(label, sorted(options, key=options.get), index=None,
                                         format_func=lambda code: f"{options[code]} · {code}")
            elif kind == "province_id":
                args[key] = st.selectbox(label, sorted(PROVINCES, key=PROVINCES.get), index=None,
                                         format_func=lambda code: f"{PROVINCES[code]} · {code}")
            else:
                assets = {
                    asset_id: " · ".join([asset_label(model, asset_id), *record.get("aliases", [])])
                    for asset_id, record in model.records.items()
                    if (kind == "structure_id" and record["category"] in CRITICALITY)
                    or (kind == "substation_id" and record["category"] == "substation")
                }
                options = sorted(assets, key=lambda asset_id: assets[asset_id].casefold())
                args[key] = st.selectbox(label, options, index=None, format_func=assets.get)
        submitted = st.form_submit_button("Esegui")
    if submitted:
        scenario = run_scenario(model, run)
        try:
            result = call_tool(name, args, "tools_panel", ToolContext(model, scenario, run, AUDIT, parameters))
        except ValueError as error:
            st.error(str(error))
            return
        st.caption(f"Latenza {result['latency_ms']} ms · audit registrato")
        from .chat_answer import build_chat_facts

        facts, evidence = build_chat_facts(model, scenario, result, result["tool_event_id"])
        citations = []
        if name == "explain_chain":
            body, citations = grounded_text("\n".join("{{" + fact["fact_id"] + "}}" for fact in facts), facts)
            st.markdown(body)
        else:
            st.write(result["summary"])
            if result["rows"]:
                table = structure_table(model, result["rows"])
                if name == "top_k_structures":
                    table = table.drop(columns="Problemi dei dati")
                st.dataframe(table, hide_index=True)
            if name == "top_k_substations":
                ranking = result["ranking"]
                if "plan" in ranking:
                    interventions = [item for item in ranking["plan"]["interventions"] if item["selected"]]
                    rows = [{"Cabina": asset_label(model, item["cabin_id"]), "Costo": euro(item["cost_eur"]),
                             "Riduzione stimata (punti)": item["priority_reduction"]} for item in interventions]
                else:
                    rows = [{"Posizione": item["rank"], "Cabina": asset_label(model, item["cabin_id"]),
                             "Impatto stimato (punti)": item["impact"], "Strutture coinvolte": item["structures"]}
                            for item in ranking["items"]]
                    if ranking["tie_cut"]:
                        st.caption("Il limite taglia un gruppo di ex aequo.")
                if rows:
                    st.dataframe(rows, hide_index=True)
        if evidence:
            write_audit(AUDIT, "tool_result", scenario=result["scenario"], evidence=evidence, payload={
                "tool": name, "tool_event_id": result["tool_event_id"], "summary": result["summary"], "citations": citations,
            })
        show_sources(evidence, citations, key=f"tool-sources:{name}")


def scenario_tab(model, mode) -> None:
    demo = st.query_params.get("demo")
    what_if = mode == "what_if"
    budget_demo = demo == CONSELICE_BUDGET and what_if
    controls_slot = st.container()
    budget_slot = st.container() if budget_demo else None
    workspace = st.container()
    with st.container():
        model = model_options(model)
    with controls_slot:
        run, scope_ids, submitted = scenario_controls(model, mode)
    if run is None:
        return

    workspace.subheader("Mappa dello scenario")
    focus_key = f"map-focus:{mode}"
    rescue_key = f"rescue-selection:{run.scenario_id}"
    frame_rescue = demo == CONSELICE_WHAT_IF and what_if and scope_ids == {"039008"}
    is_demo_view = (demo == CONSELICE_DEMO and not what_if) or (
        demo in CONSELICE_WHAT_IF_DEMOS and what_if and scope_ids == {"039008"}
    )
    if is_demo_view and focus_key not in st.session_state and CONSELICE_HOSPITAL in model.records:
        st.session_state[focus_key] = CONSELICE_HOSPITAL
    with workspace:
        focused = search_map_asset(model, focus_key, rescue_key)
    map_slot, detail_slot = workspace.columns([3, 1], gap="medium")
    figures = st.columns(4)
    figures[0].metric("Cabine ipotizzate indisponibili", len(run.unavailable))
    figures[1].metric("Possibile esposizione indiretta", sum(bool(row["flags"]["indirect_possible"]) for row in run.rows))
    label, state = ("In area allagata osservata", "flooded_area") if not what_if else ("Nell’area alluvionale simulata", "simulated_intersection")
    figures[2].metric(label, sum(row["direct_exposure"]["state"] == state for row in run.rows))
    figures[3].metric("Dati da verificare", len(run.to_verify))
    st.divider()
    if budget_slot is None:
        budget_slot = st.container()
    with budget_slot:
        budget, parameters = budget_panel(model, run, demo=budget_demo)
    budget_signature = json.dumps([budget["budget_eur"], budget["max_interventions"], parameters], sort_keys=True)

    selection = map_selection(model, run_scenario(model, run), focused) if focused else None
    with map_slot:
        picture = regional_map(model, run, budget, scope_ids, selection, frame_rescue=frame_rescue)
        map_key = f"map:{run.scenario_id}:{focused}"
        returned = ["last_object_clicked_tooltip", "last_object_clicked_count"]
        center = None
        if what_if:
            returned.append("last_clicked")
            center = flood_center_marker(tuple(run.inputs["center_lon_lat"]))
        st_folium(
            picture, height=590, use_container_width=True, key=map_key, returned_objects=returned,
            feature_group_to_add=center,
            on_change=lambda: select_map_element(map_key, focus_key, rescue_key, model, what_if=what_if),
        )
        if what_if:
            st.caption("Segnaposto arancione · centro dell’alluvione simulata.")
        water = "Azzurro · allagamento osservato." if not what_if else "Viola tratteggiato · perimetro simulato."
        st.caption(f"{water} Ambra tratteggiata · rete stimata. Camion rosso mattone · area soccorsi censita. Anello verde · intervento finanziato.")
        if selection:
            st.caption("Anello petrolio · elemento selezionato. Tratteggio petrolio · collegamento candidato. Linea ambra · rete AT ricostruita da OSM.")
    with detail_slot:
        if st.session_state.get(rescue_key):
            st.subheader(RESCUE_SITE_NAME)
            st.write("Area di ammassamento censita nel piano di protezione civile.")
            if footprint := run.inputs.get("footprint_geojson"):
                site = Point(*reversed(RESCUE_SITE_LATLON))
                if shape(footprint).covers(site):
                    st.warning("Il punto censito ricade nel perimetro alluvionale simulato.")
                else:
                    st.write("Il punto censito è fuori dal perimetro alluvionale simulato.")
            st.caption("Accessibilità da verificare per lo scenario.")
            st.link_button("Fonte · Allegato 2.7.B", RESCUE_SOURCE)
            if st.button("Torna ai collegamenti", key=f"clear:{rescue_key}"):
                st.session_state[rescue_key] = False
                st.rerun()
        elif selection:
            show_map_connections(model, selection)
        else:
            st.subheader("Collegamenti")
            st.caption("Seleziona un elemento sulla mappa o cercalo per nome, comune o ID OSM.")

    evidence = build_evidence(model, run.as_dict(), list(run.rows), budget)
    if submitted or st.session_state.get(f"logged-run:{mode}") != run.scenario_id:
        write_audit(AUDIT, "scenario", scenario=run.as_dict(), evidence=evidence, payload={"structures": run.rows})
        st.session_state[f"logged-run:{mode}"] = run.scenario_id
    budget_log_key = f"logged-budget:{run.scenario_id}"
    if st.session_state.get(budget_log_key) != budget_signature:
        write_audit(AUDIT, "budget", scenario=run.as_dict(), evidence=evidence, payload=budget)
        st.session_state[budget_log_key] = budget_signature
    st.divider()
    province = st.session_state.get(f"province:{mode}")
    municipality = run.inputs["municipality_id"] if mode == "what_if" else st.session_state.get(f"commune:{mode}:{province}")
    show_chat(model, run, budget, parameters, focused, municipality, province)
    st.session_state["active-run"] = (model.policy, model.max_depth, run, parameters)


def main() -> None:
    st.set_page_config(page_title="DOMINO AI · Emilia-Romagna", layout="wide")
    st.markdown(
        "<style>.block-container{max-width:1440px;padding-top:1.1rem;padding-bottom:3rem}"
        "[data-testid='stHeading'] h1{font-size:2rem;padding:.1rem 0}"
        "[data-testid='stHeading'] h2{padding:.1rem 0}</style>",
        unsafe_allow_html=True,
    )
    st.title("DOMINO AI")
    st.caption("Emilia-Romagna · Alluvioni e continuità dei servizi essenziali")
    try:
        version = tuple((PROCESSED / name).stat().st_mtime_ns for name in ("ingestion_report.json", "exposure.json", "graph.json"))
        model = load_model(DATA, version)
    except (OSError, ValueError) as error:
        st.error(f"Dati regionali da preparare. {error}")
        st.code("uv run --locked finale-nazionale-ai2b-contest prepare --download\n"
                "uv run --locked finale-nazionale-ai2b-contest exposure\n"
                "uv run --locked finale-nazionale-ai2b-contest graph")
        return
    demo = st.query_params.get("demo")
    if demo == CONSELICE_DEMO and not st.session_state.get("conselice-demo-initialized"):
        if "2023-05-20" in replay_days(model.exposure_doc, "EMSR664") and "039008" in set(model.municipalities["municipality_id"]):
            st.session_state.update({
                "history-kind": "Replay cumulativo",
                "province:historical": "039",
                "commune:historical:039": "039008",
                "replay-activation": "EMSR664",
                "include-trace": False,
            })
        st.session_state["conselice-demo-initialized"] = True
    if demo in CONSELICE_WHAT_IF_DEMOS and not st.session_state.get("conselice-what-if-initialized"):
        cabin = model.assets.loc[model.assets["asset_id"].eq(CONSELICE_CABIN), "geometry"]
        if not cabin.empty:
            point = cabin.iloc[0].representative_point()
            st.session_state.update({
                "province:what_if": "039",
                "flood-center:039008": (point.x, point.y),
            })
        st.session_state["conselice-what-if-initialized"] = True
    scenario_view, tools_view = st.tabs(["Scenario", "Strumenti"])
    with scenario_view:
        initial_mode = "What-if" if demo in CONSELICE_WHAT_IF_DEMOS else "Storico"
        selected_mode = st.segmented_control("Modalità", list(MODES), default=initial_mode, key="scenario-mode")
        scenario_tab(model, MODES[selected_mode or "Storico"])
    with tools_view:
        active = st.session_state.get("active-run")
        if active is None:
            st.info("Apri prima uno scenario.")
        else:
            policy, depth, run, parameters = active
            tools_tab(model.with_options(policy=policy, max_depth=depth), run, parameters)
    st.caption("Fonti · ISTAT, ISPRA IdroGEO e consumo di suolo, GSE, © OpenStreetMap contributors, Copernicus EMS © 2023 European Union, Copernicus DEM GLO-30")
