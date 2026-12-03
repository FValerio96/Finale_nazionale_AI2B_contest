import json
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import pandas as pd

from .config import scoring_config
from .copernicus import read_copernicus
from .dedup import deduplicate
from .gse import assign_areas, read_gse_areas
from .openstreetmap import OSM_URL, read_osm_assets, read_power_lines
from .power_lines import private_hv_station
from .sources import download_missing, source_file

REGION_ID = "08"
REGION_SLUG = "emilia-romagna"
ISTAT_LAYER = "Limiti01012024_g/Com01012024_g/Com01012024_g_WGS84.shp"


def prepare_region(data_dir: Path, *, download: bool = False) -> Path:
    raw = data_dir / "raw" / REGION_SLUG
    output = data_dir / "processed" / REGION_SLUG
    istat = data_dir / "C_infrastrutture" / "istat_confini_2024.zip"
    idrogeo = data_dir / "A_territorio" / "idrogeo_indicatori_comunali.csv"
    osm = raw / "emilia_romagna.osm.pbf"

    municipalities, municipal_report = read_municipalities(istat, idrogeo)
    if download:
        download_missing(OSM_URL, osm)
    if not osm.is_file():
        raise FileNotFoundError(f"Estratto OSM mancante in {osm}. Esegui prepare --download per acquisirlo.")
    assets, osm_report = read_osm_assets(osm, municipalities)
    rules = scoring_config()["dedup"]
    assets, dedup_report = deduplicate(
        assets, same_name_m=rules["same_name_m"], untyped_to_primary_m=rules["untyped_to_primary_m"],
        possible_m=rules["possible_duplicate_m"],
    )
    region = municipalities.geometry.union_all()
    gse_areas, gse_report = read_gse_areas(data_dir, region, download=download)
    assets["cod_ac"], assignment = assign_areas(assets, gse_areas)
    gse_report["assignment"] = assignment
    private = [private_hv_station(record) for record in assets.to_dict("records")]
    assets["data_issues"] = [
        json.dumps(sorted(set(json.loads(issues)) | ({"private_hv_station"} if flag else set())))
        for issues, flag in zip(assets["data_issues"], private, strict=True)
    ]
    lines, lines_report = read_power_lines(osm)
    lines = lines.loc[lines["power"].eq("line") | (lines["max_voltage_v"].fillna(0) >= 132_000)].reset_index(drop=True)
    lines_report["stored"] = len(lines)
    lines_report["private_hv_station_candidates"] = sorted(assets.loc[private, "asset_id"])
    floods, footprints, ems_report = read_copernicus(
        data_dir, raw / "copernicus", region, download=download,
    )
    report = {
        "region": {"id": REGION_ID, "name": "Emilia-Romagna"},
        "crs": "EPSG:4326",
        "municipalities": municipal_report,
        "openstreetmap": osm_report,
        "deduplication": dedup_report,
        "gse_areas": gse_report,
        "power_lines": lines_report,
        "copernicus": ems_report,
        "sources": {
            "istat": {**source_file(istat, data_dir), "reference_date": "2024-01-01"},
            "idrogeo": source_file(idrogeo, data_dir),
            "openstreetmap": {**source_file(osm, data_dir), "url": OSM_URL, "license": "ODbL 1.0"},
        },
    }
    layers = {
        "municipalities": municipalities,
        "osm_assets": assets,
        "ems_floods": floods,
        "ems_coverage": footprints,
        "gse_areas": gse_areas,
        "power_lines": lines,
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging_dir:
        staging = Path(staging_dir)
        package = staging / "emilia_romagna.gpkg"
        for name, layer in layers.items():
            layer.to_file(package, layer=name, driver="GPKG", index=False)
        report["output"] = {**source_file(package, staging), "layers": list(layers)}
        report_path = staging / "ingestion_report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        package.replace(output / package.name)
        report_path.replace(output / report_path.name)
    return output / "ingestion_report.json"


def read_municipalities(istat: Path, idrogeo: Path) -> tuple[gpd.GeoDataFrame, dict]:
    boundaries = gpd.read_file(
        f"zip://{istat.resolve()}!{ISTAT_LAYER}",
        where=f"COD_REG = {int(REGION_ID)}",
        columns=["COD_REG", "PRO_COM_T", "COD_PROV", "COMUNE"],
    ).to_crs("EPSG:4326").rename(columns={"PRO_COM_T": "municipality_id", "COMUNE": "name"})
    boundaries = boundaries.drop(columns="COD_REG")
    boundaries["municipality_id"] = boundaries["municipality_id"].astype("string").str.strip().str.zfill(6)
    boundaries["province_id"] = boundaries.pop("COD_PROV").astype("string").str.zfill(3)
    if (
        boundaries.empty
        or not boundaries["municipality_id"].str.fullmatch(r"\d{6}", na=False).all()
        or not boundaries["municipality_id"].is_unique
        or boundaries.geometry.isna().any()
    ):
        raise ValueError(f"Confini o codici comunali ISTAT non utilizzabili in {istat}")
    repaired = int((~boundaries.geometry.is_valid).sum())
    boundaries["geometry"] = boundaries.geometry.make_valid(method="structure", keep_collapsed=False)
    if boundaries.geometry.is_empty.any():
        raise ValueError(f"Geometria comunale vuota in {istat}")

    unique, indicator_quality = read_idrogeo(idrogeo)
    unique["idrogeo_available"] = True

    joined = boundaries.merge(unique, on="municipality_id", how="left", validate="one_to_one")
    joined["idrogeo_available"] = joined["idrogeo_available"].eq(True).fillna(False)
    joined = joined.sort_values("municipality_id", ignore_index=True)
    matched = int(joined["idrogeo_available"].sum())
    return joined, {
        "istat_records": len(boundaries),
        **indicator_quality,
        "matched": matched,
        "province_count": int(boundaries["province_id"].nunique()),
        "istat_geometry_repaired": repaired,
        "istat_without_indicators": sorted(joined.loc[~joined["idrogeo_available"], "municipality_id"]),
        "idrogeo_without_boundary": sorted(set(unique["municipality_id"]) - set(boundaries["municipality_id"])),
    }


def read_idrogeo(path: Path) -> tuple[pd.DataFrame, dict]:
    malformed_rows = 0

    def skip_malformed(_fields: list[str]) -> None:
        nonlocal malformed_rows
        malformed_rows += 1

    indicators = pd.read_csv(path, dtype="string", engine="python", on_bad_lines=skip_malformed,
                             na_values=["-", "—", "N/D", "n.d."])
    region_codes = normalize_code(indicators["cod_reg"], 2)
    indicators = indicators.loc[region_codes.eq(REGION_ID)].copy()
    indicators["municipality_id"] = normalize_code(indicators.pop("pro_com"), 6)
    invalid = ~indicators["municipality_id"].str.fullmatch(r"\d{6}", na=False)
    valid = indicators.loc[~invalid].drop(columns=["cod_reg", "cod_prov", "comune"]).copy()

    invalid_values = {}
    for column in valid.columns.drop("municipality_id"):
        original = valid[column].str.strip().replace("", pd.NA)
        italian = original.str.fullmatch(r"[+-]?\d+(?:\.\d{3})*,\d+", na=False)
        normalized = original.where(~italian, original.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
        numeric = pd.to_numeric(normalized, errors="coerce")
        numeric = numeric.where(~numeric.isin([float("inf"), float("-inf")]))
        invalid_count = int((original.notna() & numeric.isna()).sum())
        if invalid_count:
            invalid_values[column] = invalid_count
        valid[column] = numeric

    duplicate = valid["municipality_id"].duplicated(keep=False)
    unique = valid.drop_duplicates()
    conflict = unique["municipality_id"].duplicated(keep=False)
    return unique.loc[~conflict].copy(), {
        "idrogeo_records": len(indicators),
        "malformed_idrogeo_rows": malformed_rows,
        "invalid_idrogeo_codes": int(invalid.sum()),
        "invalid_idrogeo_values": invalid_values,
        "duplicate_idrogeo_codes": sorted(valid.loc[duplicate, "municipality_id"].unique()),
        "conflicting_idrogeo_codes": sorted(unique.loc[conflict, "municipality_id"].unique()),
    }


def normalize_code(codes: pd.Series, width: int) -> pd.Series:
    return codes.str.strip().str.replace(r"[.,]0+$", "", regex=True).str.zfill(width)
