import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from math import isfinite
from pathlib import Path

import streamlit as st
from shapely.geometry import Point
from streamlit_folium import st_folium

from .agent import analyze, build_evidence, write_audit
from .budget import InterventionParameters, optimize_budget
from .dashboard_map import asset_label, asset_name, flood_center_marker, regional_map, unavailable_connections
from .domino import DominoModel
from .prepare import REGION_SLUG
from .scenarios import HISTORICAL_DEMO, flood_what_if_run, historical_run

DATA = Path("data")
PROCESSED = DATA / "processed" / REGION_SLUG
AUDIT = PROCESSED / "audit.jsonl"
MODES = {"Storico": "historical", "What-if": "what_if"}
PROVINCES = dict(zip(["033", "034", "035", "036", "037", "038", "039", "040", "099"], [
    "Piacenza", "Parma", "Reggio Emilia", "Modena", "Bologna", "Ferrara", "Ravenna", "Forlì-Cesena", "Rimini",
], strict=True))
EXPOSURE = {
    "intersected": "Interseca l’allagamento osservato", "not_detected": "Intersezione non rilevata",
    "unknown": "Copertura insufficiente", "simulated_intersection": "Interseca l’area alluvionale simulata",
    "outside_simulated_area": "Fuori dal perimetro simulato",
}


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


def scenario_controls(model: DominoModel, mode: str):
    communes = model.municipalities
    one, two = st.columns(2)
    province_label = "Provincia in mappa" if mode == "historical" else "Provincia dello scenario"
    province = one.selectbox(province_label, [None, *PROVINCES], format_func=lambda key: PROVINCES.get(key, "Tutta l’Emilia-Romagna"), key=f"province:{mode}")
    area = communes.loc[communes["province_id"].eq(province)] if province else communes
    names = area.set_index("municipality_id")["name"].to_dict()
    mode_key = f"run:{mode}"

    if mode == "historical":
        commune = two.selectbox("Comune in mappa", [None, *sorted(names, key=names.get)], format_func=lambda key: names.get(key, "Tutti i comuni"), key=f"commune:{mode}:{province}")
        scope_ids = {commune} if commune else set(names)
        if not model.products:
            st.info("Replay disponibile dopo l’acquisizione dei prodotti Copernicus.")
            return None, scope_ids, False
        products = sorted(model.products, key=lambda key: product_label(model, key))
        default = products.index(HISTORICAL_DEMO) if HISTORICAL_DEMO in products else 0
        selected = st.selectbox("Evento e acquisizione Copernicus", products, index=default, format_func=lambda key: product_label(model, key))
        st.caption("L’area allagata è osservata. Il guasto della cabina e il beneficio degli interventi sono simulati.")
        if mode_key not in st.session_state:
            st.session_state[mode_key] = historical_run(model, selected)
        applied = st.button("Esegui simulazione", type="primary", key="run-historical")
        if applied:
            st.session_state[mode_key] = historical_run(model, selected)
        run = st.session_state[mode_key]
        if run.snapshot_id != selected:
            st.caption(f"Scenario attivo · {product_label(model, run.snapshot_id)}")
        return run, scope_ids, applied

    options = sorted(names, key=names.get)
    default = options.index("039008") if "039008" in options else 0
    commune = two.selectbox("Comune dello scenario", options, index=default, format_func=names.get, key=f"flood-commune:{province}")
    geometry = area.loc[area["municipality_id"].eq(commune)].geometry.iloc[0]
    center = flood_center(commune, geometry)
    st.subheader("Alluvione ipotetica")
    radius = st.slider("Raggio dell’area alluvionale", 0.25, 20.0, 2.5, step=0.25, format="%.2f km")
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


def points(value: float) -> str:
    return f"{value:,.2f}".replace(",", " ").replace(".", ",")


def budget_panel(model, run):
    st.subheader("Budget di prevenzione")
    overrides = st.session_state.setdefault(f"costs:{run.mode}", {})
    parameters = {key: overrides[key] for key in run.unavailable if key in overrides}
    default_budget = 1_500_000
    budget_key = f"budget:{run.mode}"
    maximum = max(10_000_000, st.session_state.get(budget_key, 0), sum(parameters.get(key, InterventionParameters()).cost_eur for key in run.unavailable))
    amount = st.slider("Budget disponibile", 0, maximum, default_budget, step=50_000, format="€ %d", key=budget_key)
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

    budget = optimize_budget(run.rows, int(amount), unavailable_cabins=run.unavailable, parameters=parameters)
    spent, residual, selected, benefited = st.columns(4)
    spent.metric("Spesa stimata", euro(budget["spent_eur"]))
    residual.metric("Budget residuo", euro(budget["remaining_eur"]))
    selected.metric("Interventi selezionati", len(budget["selected_cabin_ids"]))
    benefited.metric("Strutture beneficiarie", len(budget["beneficiary_structure_ids"]))
    st.write(f"**Indice indiretto aggregato** · Prima **{points(budget['baseline_priority'])}** · Dopo **{points(budget['residual_priority'])}** punti")
    st.caption("Benefici parziali stimati sulla continuità del servizio. Le intersezioni con l’allagamento restano quelle dello scenario.")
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


def show_sources(evidence: list[dict], citations: list[dict]) -> None:
    with st.expander("Fonti e prova del calcolo"):
        labels = {item["evidence_id"]: item for item in evidence}
        if citations:
            for citation in citations:
                names = [labels[key]["label"] for key in citation["evidence_ids"] if key in labels]
                remainder = f" · altri {len(names) - 6} riferimenti nel selettore" if len(names) > 6 else ""
                st.text(f"[{citation['number']}] " + " · ".join(names[:6]) + remainder)
        evidence_id = st.selectbox("Apri un riferimento", list(labels), format_func=lambda key: labels[key]["label"])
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
            "Cabina indisponibile": asset_label(model, cabin_id),
            "Edifici": len(buildings),
            "Collegamenti candidati": ", ".join(asset_label(model, key) for key in buildings) or "Nessun edificio candidato",
        } for cabin_id, buildings in connections.items()], hide_index=True)


def show_structures(model, run, budget, focus_id) -> None:
    if not run.rows:
        return
    scores = {row["structure_id"]: row for row in budget["structures"]}
    with st.expander("Strutture coinvolte e collegamenti"):
        ids = [row["structure_id"] for row in run.rows]
        target = st.selectbox("Struttura", ids, index=ids.index(focus_id) if focus_id in ids else 0, format_func=lambda key: asset_label(model, key), key=f"structure:{run.scenario_id}:{focus_id}")
        row = next(item for item in run.rows if item["structure_id"] == target)
        st.write(EXPOSURE[row["direct_exposure"]["state"]])
        score = scores[target]
        if score["baseline_priority"] is not None:
            st.write(f"Indice indiretto · {points(score['baseline_priority'])} → {points(score['residual_priority'])} punti")
        st.dataframe([{
            "Cabina candidata": asset_label(model, edge["cabin_id"]),
            "Distanza (m)": edge["distance_m"], "Peso": f"{edge['relative_weight']:.0%}",
            "Indisponibilità simulata": edge["assumed_unavailable"],
        } for edge in row["candidates"]], hide_index=True)


def main() -> None:
    st.set_page_config(page_title="DOMINO AI · Emilia-Romagna", layout="wide")
    st.markdown("<style>.block-container{max-width:1120px;padding-top:2rem;padding-bottom:3rem}</style>", unsafe_allow_html=True)
    st.title("DOMINO AI")
    st.caption("Emilia-Romagna · Alluvioni e continuità dei servizi essenziali")
    selected_mode = st.segmented_control("Modalità", list(MODES), default="Storico", key="scenario-mode")
    mode = MODES[selected_mode or "Storico"]
    try:
        version = tuple((PROCESSED / name).stat().st_mtime_ns for name in ("ingestion_report.json", "exposure.json", "graph.json"))
        model = load_model(DATA, version)
    except (OSError, ValueError) as error:
        st.error(f"Dati regionali da preparare. {error}")
        st.code("uv run --locked finale-nazionale-ai2b-contest prepare --download\n"
                "uv run --locked finale-nazionale-ai2b-contest exposure\n"
                "uv run --locked finale-nazionale-ai2b-contest graph")
        return

    run, scope_ids, submitted = scenario_controls(model, mode)
    if run is None:
        return
    map_slot = st.container()
    figures = st.columns(3)
    figures[0].metric("Cabine ipotizzate indisponibili", len(run.unavailable))
    figures[1].metric("Strutture coinvolte indirettamente", sum(bool(row["possible_indirect_exposure"]) for row in run.rows))
    label, state = ("Strutture con intersezione EMS", "intersected") if mode == "historical" else ("Strutture nell’area alluvionale simulata", "simulated_intersection")
    figures[2].metric(label, sum(row["direct_exposure"]["state"] == state for row in run.rows))
    analysis_slot = st.container()
    st.divider()
    budget, parameters = budget_panel(model, run)
    budget_signature = json.dumps([budget["budget_eur"], parameters], sort_keys=True)
    focus_key = f"map-focus:{run.scenario_id}"
    focused = st.session_state.get(focus_key)
    with map_slot:
        picture = regional_map(model, run, budget, scope_ids, focused)
        map_key = f"map:{run.scenario_id}"
        if mode == "what_if":
            commune = next(iter(scope_ids))
            map_key = f"{map_key}:{commune}"
            selection = st_folium(
                picture, height=450, use_container_width=True, key=map_key,
                returned_objects=["last_clicked", "last_object_clicked_tooltip"],
                feature_group_to_add=flood_center_marker(tuple(run.inputs["center_lon_lat"])),
                on_change=lambda: select_flood_center(map_key, model),
            )
            st.caption("Segnaposto arancione · centro dell’alluvione simulata.")
        else:
            selection = st_folium(picture, height=450, use_container_width=True, key=map_key, returned_objects=["last_object_clicked_tooltip"])
        tooltip = selection.get("last_object_clicked_tooltip") or ""
        clicked = tooltip.rsplit(" · ", 1)[-1]
        if clicked in model.records:
            st.session_state[focus_key] = clicked
            focused = clicked
        border = "Bordo azzurro · intersezione osservata." if mode == "historical" else "Bordo viola · intersezione con l’area simulata."
        st.caption(f"Gli archi tratteggiati riprendono il colore della cabina di origine. {border} Anello verde · intervento finanziato.")
        show_cabin_connections(model, run)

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
    show_structures(model, run, budget, focused)
    with st.expander("Qualità dei dati regionali"):
        ingest = model.report["municipalities"]
        st.caption(f"Abbinamenti ISTAT–IdroGEO · {ingest['matched']}/{ingest['istat_records']}")
        st.caption(f"Snapshot OSM · {model.report['openstreetmap']['snapshot_at']}")
        st.download_button("Scarica report di ingestione", json.dumps(model.report, ensure_ascii=False, indent=2), "ingestion_report.json", "application/json")
    st.caption("Fonti · ISTAT, ISPRA IdroGEO, © OpenStreetMap contributors, Copernicus EMS © 2023 European Union")
