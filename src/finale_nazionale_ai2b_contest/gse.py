"""Aree convenzionali GSE delle cabine primarie (D1) ed elenco CER GSE (D9)."""
import json
from datetime import datetime, timezone
from hashlib import sha1
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import geopandas as gpd
import pandas as pd

from .sources import source_file

GSE_SERVICE = (
    "https://services2.arcgis.com/pROHh69WvVijk4nR/arcgis/rest/services/"
    "GSE_DISTRIBUTORI_STANDARD/FeatureServer/1/query"
)
FALLBACK = Path("romagna") / "gse" / "gse_aree_convenzionali_romagna.geojson"
CER_FILE = Path("B_energia") / "gse_cer_italia_20251231.xlsx"
PAGE = 1000


def download_gse_areas(target: Path, bounds, *, timeout: int = 60) -> dict:
    """Scarica a pagine le aree che intersecano il riquadro della regione e le salva in GeoJSON."""
    minx, miny, maxx, maxy = bounds
    features = []
    offset = 0
    while True:
        query = urlencode({
            "where": "1=1",
            "geometry": f"{minx},{miny},{maxx},{maxy}",
            "geometryType": "esriGeometryEnvelope",
            "inSR": 4326,
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "COD_AC,RAG_SOC",
            "outSR": 4326,
            "orderByFields": "OBJECTID",
            "resultOffset": offset,
            "resultRecordCount": PAGE,
            "f": "geojson",
        })
        with urlopen(f"{GSE_SERVICE}?{query}", timeout=timeout) as response:
            page = json.load(response)
        if "error" in page:
            raise ValueError(f"Servizio GSE: {page['error']}")
        batch = page.get("features", [])
        features.extend(batch)
        if len(batch) < PAGE and not page.get("properties", {}).get("exceededTransferLimit"):
            break
        offset += len(batch)
        if not batch:
            break
    if not features:
        raise ValueError("Il servizio GSE non ha restituito aree.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
    return {"retrieved_at": datetime.now(timezone.utc).isoformat(), "url": GSE_SERVICE, "pages": offset // PAGE + 1}


def read_gse_areas(data_dir: Path, region, *, download: bool) -> tuple[gpd.GeoDataFrame, dict]:
    raw = data_dir / "raw" / "emilia-romagna" / "gse_aree.geojson"
    report = {"source": "GSE · aree convenzionali delle cabine primarie", "attribution": "Fonte: GSE"}
    if download and not raw.is_file():
        try:
            report.update(download_gse_areas(raw, region.bounds))
        except (OSError, URLError, ValueError) as error:
            report["download_error"] = str(error)
    if raw.is_file():
        path, report["scope"] = raw, "regione"
    else:
        path, report["scope"] = data_dir / FALLBACK, "riquadro_romagna"
        report["fallback"] = True
    if not path.is_file():
        raise FileNotFoundError(f"Aree convenzionali GSE mancanti: {path}")
    areas = gpd.read_file(path).to_crs("EPSG:4326")
    areas = areas.rename(columns={"COD_AC": "cod_ac", "RAG_SOC": "operator"})[["cod_ac", "operator", "geometry"]]
    repaired = int((~areas.geometry.is_valid).sum())
    areas["geometry"] = areas.geometry.make_valid()
    areas = areas.loc[areas.intersects(region)].copy()
    duplicated = int(areas["cod_ac"].duplicated().sum())
    areas = areas.dissolve("cod_ac", aggfunc="first", as_index=False).sort_values("cod_ac", ignore_index=True)
    report.update({
        **source_file(path, data_dir),
        "areas": len(areas),
        "geometry_repaired": repaired,
        "duplicated_codes_merged": duplicated,
        "operators": areas["operator"].value_counts().to_dict(),
    })
    return areas, report


def assign_areas(assets: gpd.GeoDataFrame, areas: gpd.GeoDataFrame) -> tuple[pd.Series, dict]:
    """`cod_ac` per ogni elemento, con un punto-in-poligono sul `representative_point`."""
    points = gpd.GeoDataFrame({"asset_id": assets["asset_id"].to_numpy()},
                              geometry=assets.geometry.representative_point().to_numpy(), crs=assets.crs)
    matches = points.sjoin(areas[["cod_ac", "geometry"]], predicate="within", how="left")
    multiple = matches.loc[matches["cod_ac"].notna()].groupby("asset_id")["cod_ac"].nunique()
    # Aree sovrapposte (bordi digitalizzati in modo diverso): scelta riproducibile del codice minore.
    chosen = matches.sort_values(["asset_id", "cod_ac"]).drop_duplicates("asset_id").set_index("asset_id")["cod_ac"]
    codes = assets["asset_id"].map(chosen)
    return codes.astype(object).where(codes.notna(), None), {
        "assets_without_area": int(codes.isna().sum()),
        "assets_in_multiple_areas": int((multiple > 1).sum()),
        "assets_in_multiple_areas_examples": sorted(multiple[multiple > 1].index)[:5],
    }


def cer_id(name: str, cod_ac: str, municipality: str) -> str:
    return "cer:" + sha1(f"{name}|{cod_ac}|{municipality}".encode()).hexdigest()[:12]


def read_cer(path: Path) -> tuple[pd.DataFrame, dict]:
    """Elenco CER: XLSX letto come testo, virgola decimale convertita, collegamento solo tramite `Area_Convenzionale`."""
    table = pd.read_excel(path, dtype=str)
    rows = len(table)

    def numeric(column: str) -> tuple[pd.Series, int]:
        original = table[column].astype("string").str.strip()
        comma = original.str.contains(",", regex=False, na=False)
        italian = original.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
        values = pd.to_numeric(original.where(~comma, italian), errors="coerce")
        return values, int(comma.sum())

    latitude, comma_lat = numeric("Latitudine")
    longitude, comma_lon = numeric("Longitudine")
    power, comma_power = numeric("Potenza totale (kW)")
    frame = pd.DataFrame({
        "name": table["Denominazione Comunità"].str.strip(),
        "cod_ac": table["Area_Convenzionale"].str.strip(),
        "municipality": table["Comune"].str.strip(),
        "power_kw": power,
        "latitude": latitude,
        "longitude": longitude,
    })
    base = pd.Series([cer_id(*values) for values in frame[["name", "cod_ac", "municipality"]].fillna("").itertuples(index=False)])
    # Più configurazioni con stesso nome, area e comune: suffisso ordinale nell'ordine del file.
    ordinal = base.groupby(base).cumcount()
    frame["cer_id"] = base.where(ordinal.eq(0), base + "-" + (ordinal + 1).astype(str))
    return frame, {
        **source_file(path, path.parents[1]),
        "rows": rows,
        "decimal_comma_values": {"Latitudine": comma_lat, "Longitudine": comma_lon, "Potenza totale (kW)": comma_power},
        "missing_area": int(frame["cod_ac"].isna().sum()),
        "configurations_sharing_name_area_municipality": int(ordinal.gt(0).sum()),
    }


class EnergyResources:
    """CER dell'area come «risorse da verificare»: non entrano mai nella priorità."""

    def __init__(self, data_dir: Path):
        path = data_dir / CER_FILE
        self.frame, self.report = read_cer(path) if path.is_file() else (pd.DataFrame(columns=["cod_ac"]), {"rows": 0})

    def for_area(self, cod_ac: str | None) -> list[dict]:
        if not cod_ac:
            return []
        rows = self.frame.loc[self.frame["cod_ac"].eq(cod_ac)].sort_values("cer_id")
        return [
            {**{key: (None if pd.isna(value) else value) for key, value in row.items()}, "status": "risorsa da verificare"}
            for row in rows.to_dict("records")
        ]
