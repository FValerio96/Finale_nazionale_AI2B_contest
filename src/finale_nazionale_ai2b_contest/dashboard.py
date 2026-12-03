import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from math import isfinite
from pathlib import Path

import pandas as pd
import streamlit as st
from shapely.geometry import Point, shape
from streamlit_folium import st_folium

from .agent import analyze, build_evidence, write_audit
from .budget import InterventionParameters, optimize_budget
from .dashboard_map import (
    RESCUE_SITE_ID, RESCUE_SITE_NAME, RESCUE_SITE_LATLON, RESCUE_SOURCE,
    asset_label, asset_name, flood_center_marker, regional_map, unavailable_connections,
)
from .domino import FORMULA, DominoModel
from .exposure import replay_days
from .prepare import REGION_SLUG
from .ranking import top_k_structures
from .scenarios import HISTORICAL_DEMO, flood_what_if_run, historical_run, predictive_run, replay_run
from .tools import TOOLS, ToolContext, call_tool

DATA = Path("data")
PROCESSED = DATA / "processed" / REGION_SLUG
AUDIT = PROCESSED / "audit.jsonl"
MODES = {"Storico": "historical", "What-if": "what_if"}
CONSELICE_DEMO = "conselice-20"
CONSELICE_WHAT_IF = "conselice-what-if"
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
UPSTREAM = {
    "isolated": "Isolata a monte (rete AT ricostruita da OSM)", "connected": "Collegata a monte",
    "unknown": "Stato a monte sconosciuto", "not_needed": "Già ipotizzata indisponibile",
    "not_evaluated": "Livello 2 non valutato",
}
FLAGS = {
    "direct": "Esposizione diretta", "indirect_possible": "Possibile esposizione indiretta",
    "upstream_possible": "Possibile dipendenza a monte", "to_verify": "Dati da verificare",
}
FLAG_LABELS = {**FLAGS, "indirect_robust": "Esposizione indiretta robusta"}
POLICIES = {"gse_rule_v1": "Area convenzionale GSE", "proximity_v1": "Prossimità (5 km)"}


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


def select_flood_center(map_key: str, model: DominoModel) -> None:
    click = st.session_state.get(map_key, {}).get("last_clicked")
    if not click:
        return
    lon, lat = click["lng"], click["lat"]
    event = (map_key, lon, lat)
    if event == st.session_state.get("flood-last-click"):
        return
    st.session_state["flood-last-click"] = event
    if not (isfinite(lon) and isfinite(lat)):
        return
    municipalities = model.municipalities
    containing = municipalities.loc[municipalities.geometry.covers(Point(lon, lat))]
    if containing.empty:
        st.session_state["flood-center-warning"] = "Scegli un punto dentro l’Emilia-Romagna."
        return
    chosen = containing.sort_values("municipality_id").iloc[0]
    province = chosen["province_id"] if st.session_state.get("province:what_if") is not None else None
    commune = chosen["municipality_id"]
    st.session_state["province:what_if"] = province
    st.session_state[f"flood-commune:{province}"] = commune
    st.session_state[f"flood-center:{commune}"] = (lon, lat)
    st.session_state.pop("flood-center-warning", None)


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
            day = acquisition.selectbox("Giorno del replay cumulativo", days, index=max(0, len(days) - 2),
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
    default_radius = 1.5 if st.query_params.get("demo") == CONSELICE_WHAT_IF else 2.5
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


def budget_panel(model, run):
    st.subheader("Budget di prevenzione")
    overrides = st.session_state.setdefault(f"costs:{run.mode}", {})
    parameters = {key: overrides[key] for key in run.unavailable if key in overrides}
    default_budget = 1_500_000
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
    with st.expander("Fonti e prova del calcolo"):
        labels = {item["evidence_id"]: item for item in evidence}
        if citations:
            for citation in citations:
                names = [labels[ref]["label"] for ref in citation["evidence_ids"] if ref in labels]
                remainder = f" · altri {len(names) - 6} riferimenti nel selettore" if len(names) > 6 else ""
                st.text(f"[{citation['number']}] " + " · ".join(names[:6]) + remainder)
        evidence_id = st.selectbox("Apri un riferimento", list(labels), format_func=lambda ref: labels[ref]["label"], key=f"{key}:select:{hash(tuple(labels))}")
        if evidence_id:
            reference = labels[evidence_id]
            st.caption(evidence_id)
            if reference["url"]:
                st.link_button("Apri la fonte", reference["url"])
            details = reference["details"]
            if reference["kind"] == "idrogeo" and details["value"] is not None:
                st.write(f"{details['meaning']} · **{points(details['value'])} {details['unit']}**")
            st.json(details, expanded=False)


def show_analysis(model, run, budget, evidence, budget_signature: str) -> None:
    st.subheader("Spiegazione di Qwen")
    question = st.text_input("Cosa vuoi capire?", placeholder="Con questo budget, dove interverresti e perché?", max_chars=500).strip()
    request_key = (run.scenario_id, budget_signature, question)
    preview = analyze(model, run.as_dict(), list(run.rows), budget, generate=False, evidence=evidence)

    def request_answer():
        return qwen_executor().submit(
            analyze, model, run.as_dict(), list(run.rows), budget, question=question, audit_path=AUDIT, evidence=evidence,
        )

    def read_answer(future):
        try:
            return future.result()
        except Exception as error:
            return {**preview, "status": "generation_rejected", "error": str(error)}

    @st.fragment(run_every=2)
    def show_answer() -> None:
        pending = st.session_state.get("qwen-pending")
        if pending is not None and pending[1].done():
            st.session_state["qwen-answer"] = (pending[0], read_answer(pending[1]))
            st.session_state.pop("qwen-pending", None)
            pending = None

        entry = st.session_state.get("qwen-answer")
        ready = entry is not None and entry[0] == request_key
        if st.button("Rigenera con Qwen" if ready else "Mostra risposta di Qwen", key="show-qwen-answer"):
            future = pending[1] if pending is not None and pending[0] == request_key else request_answer()
            with st.spinner("Qwen sta preparando la spiegazione…"):
                result = read_answer(future)
            entry = (request_key, result)
            st.session_state["qwen-answer"] = entry
            st.session_state.pop("qwen-pending", None)
            ready = True
        elif not ready and pending is None:
            st.session_state["qwen-pending"] = (request_key, request_answer())

        result = entry[1] if ready else preview
        if result["generative"]:
            st.caption(f"Generata in locale · {result['model']} · {result['input_tokens']} token in / {result['output_tokens']} out")
        elif ready:
            st.warning(f"Spiegazione di Qwen indisponibile. {result.get('error', '')}")
        else:
            st.info("Qwen sta preparando la spiegazione dello scenario. Nel frattempo puoi usare mappa e budget.")
        if not result["generative"]:
            st.caption("Anteprima dai calcoli verificati")
        st.markdown(result["answer"])
        show_sources(result["evidence"], result["citations"])

    show_answer()


def show_cabin_connections(model, run) -> None:
    connections = unavailable_connections(model, run)
    if not connections:
        return
    with st.expander("Edifici collegati per cabina"):
        st.dataframe([{
            "Cabina ipotizzata indisponibile": asset_label(model, cabin_id),
            "Edifici": len(buildings),
            "Collegamenti stimati": ", ".join(asset_label(model, key) for key in buildings) or "Nessun edificio candidato",
        } for cabin_id, buildings in connections.items()], hide_index=True)


def structure_table(model, rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Struttura": asset_label(model, row["structure_id"]),
        "Priorità": row["priority"],
        "Intervallo": f"{points(row['priority_lower'])} – {points(row['priority_upper'])}",
        "Allagamento osservato": EXPOSURE.get(row["direct_exposure"]["state"], row["direct_exposure"]["state"]),
        "Filtri": ", ".join(FLAG_LABELS.get(key, key) for key, value in row["flags"].items() if value) or "—",
        "Problemi dei dati": ", ".join(row["data_issues"]) or "—",
    } for row in rows])


def show_lists(model, run) -> None:
    st.subheader("Strutture coinvolte")
    chosen = st.pills("Filtri indipendenti", list(FLAGS), format_func=FLAGS.get, selection_mode="multi", key=f"flags:{run.scenario_id}")
    rows = [row for row in run.rows if all(row["flags"][key] for key in chosen or [])]
    if rows:
        st.dataframe(structure_table(model, rows), hide_index=True)
    else:
        st.caption("Nessuna struttura con priorità nota per i filtri scelti.")
    with st.expander(f"Priorità sconosciuta · dati da verificare ({len(run.to_verify)})"):
        st.caption("Mai priorità 0: una cabina candidata o la struttura stessa è fuori dalla copertura EMS, oppure mancano le candidate.")
        if run.to_verify:
            st.dataframe(structure_table(model, list(run.to_verify)[:500]), hide_index=True)
    with st.expander("Top-K delle strutture"):
        k = st.number_input("K", 1, 200, 10, key=f"top-k:{run.scenario_id}")
        ranking = top_k_structures([*run.rows, *run.to_verify], int(k))
        st.dataframe([{"#": item["rank"], "Struttura": asset_label(model, item["structure_id"]), "Priorità": item["priority"],
                       "Gruppo ex aequo": item["tie_group"]} for item in ranking["items"]], hide_index=True)
        if ranking["tie_cut"]:
            st.warning(f"K taglia un gruppo di ex aequo: restano fuori {', '.join(ranking['tied_outside_k'][:8])}.")
        st.caption(f"{ranking['ranked_total']} strutture con priorità nota; {len(ranking['to_verify'])} da verificare, escluse dal top-K.")


def show_structure_card(model, run, rows, selection_key) -> None:
    st.subheader("Scheda della struttura")
    if not rows:
        st.caption("Nessuna struttura da esaminare nello scenario.")
        return
    target = st.selectbox("Struttura", list(rows), format_func=lambda key: asset_label(model, key), key=selection_key)
    row = rows[target]
    scenario = run_scenario(model, run)
    st.metric("Punti di priorità", points(row["priority"]))
    with st.container():
        st.markdown("**Esposizione diretta**")
        direct = row["direct_exposure"]
        st.write(EXPOSURE.get(direct["state"], direct["state"]))
        features = model.exposure_doc.get("features", {})
        for feature_id in [*direct["flood_feature_ids"], *direct.get("trace_feature_ids", [])][:4]:
            info = features.get(feature_id, {})
            st.caption(f"EMS · {feature_id} · {info.get('class', '')} · {str(info.get('acquisition_at', ''))[:10]}")
    with st.expander("Collegamento elettrico stimato", expanded=True):
        st.markdown("**Collegamento elettrico stimato**")
        if not row["candidates"]:
            st.write("Nessuna candidata nei dati disponibili")
        elif len(row["candidates"]) == 1:
            st.caption("Candidata unica nei dati disponibili")
        for edge in row["candidates"]:
            method = "area convenzionale GSE" if str(edge.get("method", "")).startswith("gse") else "prossimità"
            st.caption(f"{asset_label(model, edge['cabin_id'])} · {edge.get('substation_type')} · {method} · "
                       f"{EXPOSURE.get(edge['direct_exposure']['state'])} · {UPSTREAM.get(edge['upstream_state'], edge['upstream_state'])}")
        if row.get("cod_ac"):
            st.caption(f"Area GSE {row['cod_ac']} · Fonte: GSE")
    with st.container():
        st.markdown("**Fuori servizio simulato**")
        involved = [edge for edge in row["candidates"] if edge["assumed_unavailable"]]
        st.write(", ".join(asset_name(model, edge["cabin_id"]) for edge in involved) or "Nessuna cabina ipotizzata indisponibile")
        isolated = [edge for edge in row["candidates"] if edge["upstream_state"] == "isolated"]
        if isolated:
            st.caption("Possibile dipendenza a monte: " + ", ".join(asset_name(model, edge["cabin_id"]) for edge in isolated))

    with st.expander("Calcolo della priorità"):
        st.write(f"Intervallo {points(row['priority_lower'])} – {points(row['priority_upper'])}")
        st.caption(f"{FORMULA}. Peso {row['criticality']:g} · E_dir {row['E_dir']} · E_ind {row['E_ind']} "
                   f"(min {row['E_ind_all']}, max {row['E_ind_any']}) · politica {row['policy']} · livello {row['max_depth']}")
    if row["data_issues"]:
        st.caption("Problemi dei dati · " + ", ".join(row["data_issues"]))
    if row.get("aliases"):
        st.caption("Alias OSM fusi · " + ", ".join(row["aliases"]))
    with st.expander("Sensibilità"):
        st.dataframe([{"Politica": POLICIES.get(item["policy"], item["policy"]), "Livello": item["max_depth"],
                       "Tracce": "incluse" if item["include_flood_trace"] else "escluse", "Priorità": item["priority"],
                       "Massimo": item["priority_upper"]} for item in model.sensitivity(target, scenario)], hide_index=True)
    resources = model.energy.for_area(row.get("cod_ac")) if model.energy else []
    with st.expander(f"CER dell’area · risorse da verificare ({len(resources)})"):
        st.caption("Le CER non cambiano nessuna priorità.")
        if resources:
            st.dataframe([{"CER": item["name"], "Comune": item["municipality"], "Potenza (kW)": item["power_kw"]} for item in resources], hide_index=True)
    if row["candidates"]:
        cabin = st.selectbox("Simula fuori servizio di una cabina della scheda", [edge["cabin_id"] for edge in row["candidates"]],
                             format_func=lambda key: asset_label(model, key), key=f"simulate:{run.scenario_id}:{target}")
        if st.button("Simula fuori servizio", key=f"simulate-button:{run.scenario_id}:{target}"):
            result = call_tool("simulate_outage", {"cabin_ids": [cabin], "limit": 50}, "gui", ToolContext(model, scenario, run, AUDIT))
            st.write(result["summary"])
            if result["rows"]:
                st.dataframe(structure_table(model, result["rows"]), hide_index=True)


def run_scenario(model, run):
    """Lo `Scenario` del run attivo, ricostruito con la politica e il livello scelti, per sensibilità e strumenti."""
    if run.inputs.get("replay_id"):
        return model.scenario(None, replay=(run.inputs["activation"], run.inputs["day"]),
                              include_flood_trace=run.inputs["include_flood_trace"])
    if run.mode == "historical":
        return model.scenario(run.snapshot_id, include_flood_trace=run.inputs.get("include_flood_trace", False))
    if run.scenario is not None:
        return run.scenario
    from .domino import Scenario

    return Scenario(None, run.unavailable, run.mode)


def tools_tab(model, run) -> None:
    st.subheader("Strumenti")
    st.caption("Ogni tool del registro, con un modulo generato dal suo schema. Stesso risultato e stesso audit della via usata da Qwen.")
    names = list(TOOLS)
    name = st.selectbox("Tool", names, format_func=lambda key: TOOLS[key].label, key="tool-name")
    tool = TOOLS[name]
    st.caption(tool.description)
    with st.form(f"tool-form:{name}"):
        args = {}
        for key, spec in tool.schema.items():
            label = spec.get("label", key)
            kind = spec["type"]
            if kind == "enum":
                args[key] = st.selectbox(label, spec["options"], index=spec["options"].index(spec.get("default", spec["options"][0])))
            elif kind == "int":
                args[key] = int(st.number_input(label, spec.get("min", 0), spec.get("max", 10**10), spec.get("default") or spec.get("min", 0)))
            elif kind == "bool":
                args[key] = st.checkbox(label, value=spec.get("default", False))
            elif kind == "substation_list":
                text = st.text_input(label, placeholder="way/363693691, way/372964137")
                args[key] = [item.strip() for item in text.split(",") if item.strip()]
            elif kind == "municipality_id":
                options = model.municipalities.set_index("municipality_id")["name"].to_dict()
                args[key] = st.selectbox(label, [None, *sorted(options, key=options.get)], format_func=lambda c: options.get(c, "Tutti"))
            else:
                args[key] = st.text_input(label).strip() or None
        submitted = st.form_submit_button("Esegui")
    if submitted:
        try:
            result = call_tool(name, args, "tools_panel", ToolContext(model, run_scenario(model, run), run, AUDIT))
        except ValueError as error:
            st.error(str(error))
            return
        st.success(result["summary"])
        st.caption(f"Latenza {result['latency_ms']} ms · audit registrato")
        if result["rows"]:
            st.dataframe(structure_table(model, result["rows"]), hide_index=True)
            show_sources(build_evidence(model, run.as_dict(), result["rows"]), [], key=f"tool-sources:{name}")
        for extra in ("ranking", "budget", "resources", "score", "model"):
            if extra in result:
                st.json(result[extra], expanded=False)


def model_tab(model) -> None:
    from .flood_model.scoring import asset_scores, model_report

    st.subheader("Modello ML · suscettibilità all’allagamento")
    report = model_report(DATA)
    if report is None:
        st.info("Report del modello non disponibile. Esegui `finale-nazionale-ai2b-contest flood-model`.")
        return
    gate = report["gate"]
    summary = report["evaluation"]["summary"]
    st.caption("Punteggio sperimentale di suscettibilità all’allagamento: non è una probabilità di allagamento né di blackout. "
               "Non entra nella priorità e non modifica lo stato osservato.")
    a, b, c = st.columns(3)
    a.metric("ROC-AUC media (5 fold spaziali)", f"{summary['HGB_fm1']['mean_roc_auc']:.3f}")
    b.metric(f"Baseline migliore · {gate['best_baseline']}", f"{summary[gate['best_baseline']]['mean_roc_auc']:.3f}")
    c.metric("Punteggio ammesso dal gate", report["admitted_scorer"] or "nessuno")
    st.dataframe([{"Modello": name, "ROC-AUC media": v["mean_roc_auc"], "Minimo fold": v["min_fold_roc_auc"],
                   "PR-AUC media": v["mean_pr_auc"], "Brier": v["mean_brier"]} for name, v in summary.items()], hide_index=True)
    with st.expander("Per fold: campioni, prevalenza, metriche e controlli contro la fuga di dati"):
        st.dataframe([{"Fold": f["fold"], "Train": f["train_samples"], "Test": f["test_samples"], "Prevalenza test": f["test_prevalence"],
                       **{name: v["roc_auc"] for name, v in f["scorers"].items()},
                       "Blocchi condivisi": f["leakage_checks"]["shared_blocks"],
                       "Distanza min train-test (m)": f["leakage_checks"]["min_train_test_distance_m"],
                       "AUC etichette permutate": f["leakage_checks"].get("shuffled_label_auc")} for f in report["evaluation"]["folds"]], hide_index=True)
    relative = gate["model_vs_best_baseline"]
    st.write(f"Gate: margine medio sulla baseline migliore {relative['mean_margin']:+.3f}, fold con +0,03: "
             f"{relative['folds_with_margin']}/5 → modello {'ammesso' if gate['model_passed'] else 'non ammesso'}.")
    st.caption(gate["rule"])
    scores = asset_scores(DATA)
    if scores:
        frame = pd.DataFrame([{"asset_id": key, **value} for key, value in scores["assets"].items()
                              if not value["outside_training_area"] and model.records.get(key, {}).get("category") == "substation"])
        if not frame.empty:
            pts = model.assets.set_index("asset_id").geometry.representative_point()
            frame["lat"] = [pts[key].y for key in frame["asset_id"]]
            frame["lon"] = [pts[key].x for key in frame["asset_id"]]
            frame["size"] = 20 + 200 * frame["model_score"]
            st.map(frame, latitude="lat", longitude="lon", size="size")
            st.caption("Cabine nell’area di addestramento; dimensione proporzionale al punteggio sperimentale del modello.")
    if report["admitted_scorer"]:
        if st.button("Genera scenario predittivo", key="predictive"):
            run = predictive_run(model)
            st.info(f"Scenario simulato: {len(run.unavailable)} cabine candidate sopra la soglia di {run.inputs['scorer']} "
                    f"sono ipotizzate indisponibili. {len(run.rows)} strutture coinvolte.")
            if run.rows:
                st.dataframe(structure_table(model, list(run.rows)), hide_index=True)
    else:
        st.caption("Nessun punteggio ammesso: lo scenario predittivo non è disponibile.")


def scenario_tab(model, mode) -> None:
    controls_slot = st.container()
    workspace = st.container()
    with st.container():
        model = model_options(model)
    with controls_slot:
        run, scope_ids, submitted = scenario_controls(model, mode)
    if run is None:
        return
    workspace.subheader("Mappa dello scenario")
    map_slot, detail_slot = workspace.columns([3, 1], gap="medium")
    figures = st.columns(4)
    figures[0].metric("Cabine ipotizzate indisponibili", len(run.unavailable))
    figures[1].metric("Possibile esposizione indiretta", sum(bool(row["flags"]["indirect_possible"]) for row in run.rows))
    label, state = ("In area allagata osservata", "flooded_area") if mode == "historical" else ("Nell’area alluvionale simulata", "simulated_intersection")
    figures[2].metric(label, sum(row["direct_exposure"]["state"] == state for row in run.rows))
    figures[3].metric("Dati da verificare", len(run.to_verify))
    analysis_slot = st.container()
    st.divider()
    budget, parameters = budget_panel(model, run)
    budget_signature = json.dumps([budget["budget_eur"], budget["max_interventions"], parameters], sort_keys=True)
    rows = {row["structure_id"]: row for row in [*run.rows, *run.to_verify]}
    selection_key = f"structure:{run.scenario_id}"
    rescue_key = f"rescue-selection:{run.scenario_id}"
    demo = st.query_params.get("demo")
    frame_rescue = demo == CONSELICE_WHAT_IF and mode == "what_if" and scope_ids == {"039008"}
    if rows and st.session_state.get(selection_key) not in rows:
        if (demo == CONSELICE_DEMO and mode == "historical" or frame_rescue) and CONSELICE_HOSPITAL in rows:
            st.session_state[selection_key] = CONSELICE_HOSPITAL
        else:
            st.session_state[selection_key] = next(
                (key for key, row in rows.items() if row["municipality_id"] in scope_ids), next(iter(rows)),
            )
    focused = st.session_state.get(selection_key)
    with map_slot:
        picture = regional_map(model, run, budget, scope_ids, focused, frame_rescue=frame_rescue)
        map_key = f"map:{run.scenario_id}"
        if mode == "what_if":
            commune = next(iter(scope_ids))
            map_key = f"{map_key}:{commune}"
            selection = st_folium(
                picture, height=590, use_container_width=True, key=map_key,
                returned_objects=["last_clicked", "last_object_clicked_tooltip", "last_object_clicked_count"],
                feature_group_to_add=flood_center_marker(tuple(run.inputs["center_lon_lat"])),
                on_change=lambda: select_flood_center(map_key, model),
            )
            st.caption("Segnaposto arancione · centro dell’alluvione simulata.")
        else:
            selection = st_folium(
                picture, height=590, use_container_width=True, key=map_key,
                returned_objects=["last_object_clicked_tooltip", "last_object_clicked_count"],
            )
        tooltip = selection.get("last_object_clicked_tooltip") or ""
        clicked = tooltip.rsplit(" · ", 1)[-1].strip()
        click_key = f"last-selection:{map_key}"
        click_event = (clicked, selection.get("last_object_clicked_count"))
        if (clicked in rows or clicked == RESCUE_SITE_ID) and st.session_state.get(click_key) != click_event:
            st.session_state[click_key] = click_event
            st.session_state[rescue_key] = clicked == RESCUE_SITE_ID
            if clicked in rows and focused != clicked:
                st.session_state[selection_key] = clicked
                st.rerun()
        water = "Azzurro · allagamento osservato." if mode == "historical" else "Viola tratteggiato · perimetro simulato."
        st.caption(f"{water} Ambra tratteggiata · rete stimata. Camion rosso mattone · area soccorsi censita. Anello verde · intervento finanziato.")
        if mode == "historical":
            st.caption("Provincia e comune regolano la vista della mappa. I conteggi e il budget si riferiscono al replay attivo.")
        show_cabin_connections(model, run)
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
            if st.button("Torna alla struttura", key=f"clear:{rescue_key}"):
                st.session_state[rescue_key] = False
                st.rerun()
        else:
            show_structure_card(model, run, rows, selection_key)

    evidence = build_evidence(model, run.as_dict(), list(run.rows), budget)
    if submitted or st.session_state.get(f"logged-run:{mode}") != run.scenario_id:
        write_audit(AUDIT, "scenario", scenario=run.as_dict(), evidence=evidence, payload={"structures": run.rows})
        st.session_state[f"logged-run:{mode}"] = run.scenario_id
    budget_log_key = f"logged-budget:{run.scenario_id}"
    if st.session_state.get(budget_log_key) != budget_signature:
        write_audit(AUDIT, "budget", scenario=run.as_dict(), evidence=evidence, payload=budget)
        st.session_state[budget_log_key] = budget_signature
    with analysis_slot:
        show_analysis(model, run, budget, evidence, budget_signature)
    show_lists(model, run)
    st.session_state["active-run"] = (model.policy, model.max_depth, run)
    with st.expander("Qualità dei dati regionali"):
        report = model.report
        ingest = report["municipalities"]
        st.caption(f"Abbinamenti ISTAT–IdroGEO · {ingest['matched']}/{ingest['istat_records']}")
        st.caption(f"Snapshot OSM · {report['openstreetmap']['snapshot_at']}")
        if "deduplication" in report:
            st.caption(f"Deduplicazione · {report['deduplication']['merged_records']} elementi fusi, "
                       f"{len(report['deduplication']['possible_duplicates'])} possibili duplicati, "
                       f"{len(report['deduplication']['category_conflicts'])} nomi in conflitto con la categoria")
        if "gse_areas" in report:
            st.caption(f"Aree convenzionali GSE · {report['gse_areas']['areas']} ({report['gse_areas']['scope']}) · Fonte: GSE")
        st.download_button("Scarica report di ingestione", json.dumps(report, ensure_ascii=False, indent=2), "ingestion_report.json", "application/json")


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
                "replay-day:EMSR664": "2023-05-20",
                "include-trace": False,
            })
        st.session_state["conselice-demo-initialized"] = True
    if demo == CONSELICE_WHAT_IF and not st.session_state.get("conselice-what-if-initialized"):
        cabin = model.assets.loc[model.assets["asset_id"].eq(CONSELICE_CABIN), "geometry"]
        if not cabin.empty:
            point = cabin.iloc[0].representative_point()
            st.session_state.update({
                "province:what_if": "039",
                "flood-center:039008": (point.x, point.y),
            })
        st.session_state["conselice-what-if-initialized"] = True
    scenario_view, tools_view, model_view = st.tabs(["Scenario", "Strumenti", "Modello"])
    with scenario_view:
        initial_mode = "What-if" if demo == CONSELICE_WHAT_IF else "Storico"
        selected_mode = st.segmented_control("Modalità", list(MODES), default=initial_mode, key="scenario-mode")
        scenario_tab(model, MODES[selected_mode or "Storico"])
    with tools_view:
        active = st.session_state.get("active-run")
        if active is None:
            st.info("Apri prima uno scenario.")
        else:
            policy, depth, run = active
            tools_tab(model.with_options(policy=policy, max_depth=depth), run)
    with model_view:
        model_tab(model)
    st.caption("Fonti · ISTAT, ISPRA IdroGEO e consumo di suolo, GSE, © OpenStreetMap contributors, Copernicus EMS © 2023 European Union, Copernicus DEM GLO-30")
