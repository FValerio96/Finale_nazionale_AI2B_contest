import json
from html import escape
from pathlib import Path

import folium
import geopandas as gpd
import streamlit as st
from branca.element import Element
from shapely.geometry import shape

from .domino import DominoModel
from .scenarios import ScenarioRun

TYPES = {"substation": "Cabina", "hospital": "Ospedale", "nursing_home": "RSA", "school": "Scuola"}
SYMBOLS = {"substation": "ϟ", "hospital": "+", "nursing_home": "+", "school": "■"}
GRID_COLOR = "#8a4c10"
RESCUE_SITE_ID = "rescue:via-del-pero"
RESCUE_SITE_NAME = "Via del Pero · Lugo"
RESCUE_SITE_LATLON = (44 + 25 / 60 + 35.81 / 3600, 11 + 55 / 60 + 15.09 / 3600)
RESCUE_SOURCE = "https://allertameteo.regione.emilia-romagna.it/c/document_library/get_file?groupId=50169&uuid=181d191f-ec8c-872d-ba1a-3cf32804995c"
MAP_STYLE = """
<style>
.leaflet-container {background:#eaece3;color:#163a3e;border-radius:12px;}
.leaflet-tile-pane {filter:sepia(.22) saturate(.62) contrast(.91) brightness(1.05);}
.leaflet-div-icon.domino-icon {background:transparent;border:0;}
.domino-icon__node {box-sizing:border-box;width:24px;height:24px;display:grid;place-items:center;
  border:2px solid #fffefa;border-radius:100%;font:bold 14px/1 system-ui;
  color:#fffefa;box-shadow:0 2px 6px #163a3e45;}
.domino-icon__node--cabin {border-radius:8px;font-size:19px;}
.domino-icon__node--observed {outline:2px solid #337f92;}
.domino-icon__node--simulated {outline:2px dashed #665391;}
.domino-icon__node--selected {outline:3px solid #376746;outline-offset:2px;}
.domino-icon__node--rescue {width:32px;height:32px;border-radius:9px;background:#a33f31;}
.domino-icon__label {position:absolute;top:31px;left:50%;transform:translateX(-50%);white-space:nowrap;
  padding:2px 5px;border-radius:4px;background:#fffefa;font:650 11px/1.2 system-ui;color:#163a3e;
  box-shadow:0 1px 5px #163a3e24;}
.leaflet-control-layers {background:#fffefa!important;color:#163a3e!important;}
.leaflet-control-scale-line {color:#163a3e;background:#fffefa;border-color:#687c73;}
</style>
"""


def asset_name(model: DominoModel, asset_id: str) -> str:
    if asset_id in model.records:
        record = model.records[asset_id]
        return record["name"] or TYPES[record["category"]]
    return asset_id


def asset_label(model: DominoModel, asset_id: str) -> str:
    return f"{asset_name(model, asset_id)} · {asset_id}"


def unavailable_connections(model: DominoModel, run: ScenarioRun) -> dict[str, list[str]]:
    return {key: sorted(model.graph.successors(key)) for key in sorted(run.unavailable)}


def connection_arc(layer, start, end, cabin: str, building: str, color: str, bend: float) -> None:
    dy, dx = end[0] - start[0], end[1] - start[1]
    coordinates = [
        (start[0] + t * dy + 4 * t * (1 - t) * bend * dx,
         start[1] + t * dx - 4 * t * (1 - t) * bend * dy)
        for t in (0, 0.25, 0.5, 0.75, 1)
    ]
    folium.PolyLine(
        coordinates, color=color, weight=3.5, opacity=0.95, dash_array="7 6",
        tooltip=f"{escape(cabin)} → {escape(building)} · collegamento candidato",
    ).add_to(layer)


@st.cache_data(show_spinner=False, max_entries=32)
def map_layers(package: Path, version: str, snapshot_id: str | None, replay: tuple[str, str] | None = None) -> dict:
    municipalities = gpd.read_file(package, layer="municipalities", columns=["name", "municipality_id", "province_id"])
    layers = {"municipalities": display_geometries(municipalities, tolerance=80)}
    if snapshot_id or replay:
        if replay:
            # Replay cumulativo: tutte le feature e le coperture dell'attivazione acquisite fino al giorno scelto.
            condition = "snapshot_id LIKE '" + replay[0].replace("'", "''") + "-%'"
        else:
            condition = "snapshot_id = '" + snapshot_id.replace("'", "''") + "'"
        floods = gpd.read_file(package, layer="ems_floods", columns=["class", "acquisition_at"], where=condition)
        footprint = gpd.read_file(package, layer="ems_coverage", columns=["source_id", "acquisition_at"], where=condition)
        if replay:
            floods = floods.loc[floods["acquisition_at"].fillna("9999").str[:10] <= replay[1]]
            footprint = footprint.loc[footprint["acquisition_at"].fillna("9999").str[:10] <= replay[1]]
        layers["floods"] = display_geometries(floods.loc[floods["class"].eq("flooded_area")].drop(columns="acquisition_at"), tolerance=15)
        layers["traces"] = display_geometries(floods.loc[floods["class"].eq("flood_trace")].drop(columns="acquisition_at"), tolerance=15)
        layers["coverage"] = display_geometries(footprint.drop(columns="acquisition_at"), tolerance=30)
    return layers


@st.cache_data(show_spinner=False, max_entries=64)
def gse_area_layer(package: Path, version: str, cod_ac: str) -> dict | None:
    condition = "cod_ac = '" + cod_ac.replace("'", "''") + "'"
    try:
        areas = gpd.read_file(package, layer="gse_areas", where=condition)
    except Exception:  # GeoPackage precedente senza il layer
        return None
    return display_geometries(areas, tolerance=20) if len(areas) else None


def display_geometries(frame: gpd.GeoDataFrame, tolerance: float) -> dict:
    projected = frame.to_crs("EPSG:32632")
    simplified = projected.set_geometry(projected.geometry.simplify(tolerance)).to_crs("EPSG:4326")
    return json.loads(simplified.to_json(drop_id=True))


def styled_map(**kwargs) -> folium.Map:
    result = folium.Map(**kwargs)
    result.get_root().header.add_child(Element(MAP_STYLE))
    return result


def flood_center_marker(center: tuple[float, float]) -> folium.FeatureGroup:
    lon, lat = center
    group = folium.FeatureGroup(name="Centro scelto")
    folium.Marker(
        (lat, lon), title="Centro scelto per la simulazione", interactive=False,
        icon=folium.Icon(color="orange", icon="crosshairs", prefix="fa"),
    ).add_to(group)
    return group


def map_marker(layer, coords, identifier: str, label: str, category: str, color: str, *, selected: bool, observed: bool = False, simulated: bool = False, show_label: bool = False) -> None:
    css = "domino-icon__node"
    if category == "substation":
        css += " domino-icon__node--cabin"
    if selected:
        css += " domino-icon__node--selected"
    if observed:
        css += " domino-icon__node--observed"
    if simulated:
        css += " domino-icon__node--simulated"
    node = f'<span class="{css}" style="background:{color}">{SYMBOLS[category]}</span>'
    if show_label:
        node += f'<span class="domino-icon__label">{escape(label)}</span>'
    tooltip = f"{escape(label)} · {escape(identifier)}"
    folium.Marker(
        coords, tooltip=tooltip, title=tooltip,
        icon=folium.DivIcon(icon_size=(24, 24), icon_anchor=(12, 12), html=node, class_name="domino-icon leaflet-div-icon"),
    ).add_to(layer)


def regional_map(model: DominoModel, run: ScenarioRun, budget: dict, scope_ids: set[str], focused_id: str | None,
                 *, frame_rescue: bool = False) -> folium.Map:
    view = styled_map(tiles="OpenStreetMap", control_scale=True, prefer_canvas=True)
    replay = (run.inputs["activation"], run.inputs["day"]) if run.inputs.get("replay_id") else None
    layers = map_layers(model.package, model.report["output"]["sha256"], run.snapshot_id, replay)
    boundary = layers["municipalities"]
    if scope_ids:
        boundary["features"] = [feature for feature in boundary["features"] if feature["properties"]["municipality_id"] in scope_ids]
    folium.GeoJson(
        boundary, name="Comuni ISTAT", style_function=lambda _: {"color": "#6b8074", "weight": 1, "fillOpacity": 0.04},
        tooltip=folium.GeoJsonTooltip(fields=["name"], labels=False),
    ).add_to(view)
    for key, name, color, opacity, show in [
        ("coverage", "Copertura Copernicus", "#788a85", 0.09, False),
        ("floods", "Allagamento osservato", "#337f92", 0.32, True),
        ("traces", "Tracce di piena", "#598997", 0.18, False),
    ]:
        layer = layers.get(key)
        if layer and layer["features"]:
            style = {"color": color, "fillColor": color, "fillOpacity": opacity, "weight": 1}
            folium.GeoJson(layer, name=name, show=show, style_function=lambda _, layer_style=style: layer_style).add_to(view)
    footprint = run.inputs.get("footprint_geojson")
    if footprint:
        folium.GeoJson(
            footprint, name="Area alluvionale simulata",
            style_function=lambda _: {"color": "#665391", "fillColor": "#8f7cb8", "fillOpacity": 0.22,
                                      "weight": 2.5, "dashArray": "6 6"},
            tooltip="Perimetro ipotetico di alluvione",
        ).add_to(view)

    points = model.assets.set_index("asset_id").geometry.representative_point()
    affected = {row["structure_id"] for row in run.rows if row["possible_indirect_exposure"]}
    direct = {row["structure_id"] for row in run.rows if row["direct_exposure"]["state"] == "flooded_area"}
    simulated = {row["structure_id"] for row in run.rows if row["direct_exposure"]["state"] == "simulated_intersection"}
    interventions = set(budget["selected_cabin_ids"])
    connections = unavailable_connections(model, run)
    focal_ids = set(connections) | {key for buildings in connections.values() for key in buildings} | direct | simulated
    observed = direct | (set(run.unavailable) if run.mode in ("historical", "replay") else set())
    lines = folium.FeatureGroup(name="Rete elettrica stimata", show=True).add_to(view)
    for i, (cabin_id, buildings) in enumerate(connections.items()):
        start = points[cabin_id]
        for building_id in buildings:
            end = points[building_id]
            connection_arc(lines, (start.y, start.x), (end.y, end.x), asset_label(model, cabin_id),
                           asset_label(model, building_id), GRID_COLOR, (i % 5 - 2) * 0.065)

    for row in [*run.rows, *(r for r in getattr(run, "to_verify", ()) if r["structure_id"] == focused_id)]:
        target_id = row["structure_id"]
        if target_id not in points:
            continue
        for edge in row["candidates"]:
            origin_id = edge["cabin_id"]
            if origin_id not in points or origin_id in connections or focused_id not in (target_id, origin_id):
                continue
            start = points[origin_id]
            end = points[target_id]
            method = "area convenzionale GSE" if str(edge.get("method", "")).startswith("gse") else "prossimità"
            folium.PolyLine(
                [(start.y, start.x), (end.y, end.x)], color=GRID_COLOR,
                weight=2.3, opacity=0.8, dash_array="5 8", tooltip=f"Collegamento elettrico stimato ({method})",
            ).add_to(lines)
            focal_ids.add(origin_id)
            path = edge.get("upstream_path") or []
            if len(path) > 1 and all(key in points for key in path):
                folium.PolyLine(
                    [(points[key].y, points[key].x) for key in path], color=GRID_COLOR, weight=3, opacity=0.9,
                    tooltip=f"Possibile dipendenza a monte (rete AT ricostruita da OSM) · {edge.get('upstream_state')}",
                ).add_to(lines)
                focal_ids.update(path)
        if focused_id == target_id and row.get("cod_ac"):
            area = gse_area_layer(model.package, model.report["output"]["sha256"], row["cod_ac"])
            if area:
                folium.GeoJson(area, name=f"Area convenzionale GSE {row['cod_ac']}",
                    style_function=lambda _: {"color": "#55796b", "fillOpacity": 0.04, "weight": 2, "dashArray": "4 4"},
                               tooltip=f"Area convenzionale GSE · {row['cod_ac']} · Fonte: GSE").add_to(view)

    markers = folium.FeatureGroup(name="Elementi nello scenario").add_to(view)
    if focused_id in points:
        focal_ids.add(focused_id)
    for asset_id in sorted(focal_ids):
        point = points[asset_id]
        category = model.records[asset_id]["category"]
        color = GRID_COLOR if category == "substation" else "#163a3e" if asset_id in affected | direct | simulated else "#526861"
        map_marker(markers, (point.y, point.x), asset_id, asset_name(model, asset_id), category, color,
                   selected=asset_id in interventions, observed=asset_id in observed,
                   simulated=asset_id in simulated or bool(footprint and asset_id in run.unavailable),
                   show_label=asset_id == focused_id or (asset_id in connections and len(connections) <= 8))

    rescue = folium.FeatureGroup(name="Aree soccorsi", show=True).add_to(view)
    rescue_icon = '<span class="domino-icon__node domino-icon__node--rescue"><i class="fa fa-truck" aria-hidden="true"></i></span>'
    if frame_rescue:
        rescue_icon += '<span class="domino-icon__label">Area soccorsi · Lugo</span>'
    folium.Marker(
        RESCUE_SITE_LATLON,
        tooltip=f"Area soccorsi · {RESCUE_SITE_NAME} · {RESCUE_SITE_ID}",
        title="Area di ammassamento presso Via del Pero, Lugo",
        icon=folium.DivIcon(
            icon_size=(32, 32), icon_anchor=(16, 16), class_name="domino-icon leaflet-div-icon",
            html=rescue_icon,
        ),
    ).add_to(rescue)

    choosing_new_commune = run.mode == "what_if" and scope_ids != {run.inputs.get("municipality_id")}
    filtered_replay = run.mode in ("historical", "replay") and 0 < len(scope_ids) < len(model.municipalities)
    if not filtered_replay and not choosing_new_commune and (footprint or (focal_ids and (connections or run.mode in ("historical", "replay")))):
        bounds_parts = []
        if footprint:
            bounds_parts.append(shape(footprint).bounds)
        if focal_ids:
            bounds_parts.append(points.loc[list(focal_ids)].total_bounds)
        if frame_rescue:
            lat, lon = RESCUE_SITE_LATLON
            bounds_parts.append((lon, lat, lon, lat))
        west, south, east, north = (min(parts) if i < 2 else max(parts) for i, parts in enumerate(zip(*bounds_parts, strict=True)))
        padding = max((east - west) * 0.15, (north - south) * 0.15, 0.012)
        bounds = [(south - padding, west - padding), (north + padding, east + padding)]
    else:
        scope = model.municipalities.loc[model.municipalities["municipality_id"].isin(scope_ids)]
        west, south, east, north = (scope if not scope.empty else model.municipalities).total_bounds
        bounds = [(south, west), (north, east)]
    view.fit_bounds(bounds, padding=(22, 22))
    folium.LayerControl(position="topright").add_to(view)
    return view
