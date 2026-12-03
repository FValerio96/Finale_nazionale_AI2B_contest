"""Confronta soglia radar e ML con EMSR664, lasciando fuori una zona per volta.

Esecuzione riproducibile, con accesso ai cataloghi pubblici:
  uv run --no-project --with 'numpy==2.5.5' --with 'rasterio==1.5.2' \
    --with 'scikit-learn==1.9.1' --with planetary-computer --with 'pillow==13.0.0' \
    python scripts/satellite_spike.py /tmp/effetto-domino-satellite

L'output contiene metriche JSON e mappe PNG. La cache locale consente di
ripetere l'analisi senza scaricare di nuovo le finestre raster.
"""

import argparse
import json
from pathlib import Path
from statistics import mean
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import planetary_computer
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom
from scipy.ndimage import distance_transform_edt, uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc/items/"
EMS = "https://rapidmapping.emergency.copernicus.eu/backend/EMSR664"
BEFORE = "S1A_IW_GRDH_1SDV_20230428T051944_20230428T052009_048292_05CEBB_rtc"
AFTER = "S1A_IW_GRDH_1SDV_20230522T051946_20230522T052011_048642_05D9B6_rtc"
AREAS = (
    ("01", 2, 10, "Forlì", "10:27:00Z"),
    ("03", 1, 2, "Castel Bolognese", "10:26:59Z"),
    ("05", 2, 2, "Cesena", "10:18:02Z"),
)
CRS = "EPSG:32633"
RESOLUTION = 30
BUFFER_METERS = 1000


def fetch(url):
    with urlopen(url, timeout=60) as response:
        return response.read()


def ems_layers(output):
    layers = []
    xs, ys = [], []
    for code, version, source_id, name, _ in AREAS:
        archive_name = f"EMSR664_AOI{code}_GRA_PRODUCT_v{version}.zip"
        url = f"{EMS}/AOI{code}/GRA_PRODUCT/{archive_name}"
        archive = output / archive_name
        if not archive.exists():
            archive.write_bytes(fetch(url))
        with ZipFile(archive) as product:
            def read(layer):
                file = next(n for n in product.namelist() if f"{layer}_" in n and n.endswith(".json"))
                for feature in json.loads(product.read(file))["features"]:
                    yield feature["properties"], transform_geom("EPSG:4326", CRS, feature["geometry"])

            bounds = [g for _, g in read("areaOfInterestA")]
            coverage = [g for p, g in read("imageFootprintA") if p["or_src_id"] == source_id]
            events = list(read("observedEventA"))
        polygons = [g for p, g in events if p["notation"] == "Flooded area"]
        excluded = [g for p, g in events if p["notation"] != "Flooded area"]
        for geometry in bounds:
            west, south, east, north = rasterio.features.bounds(geometry)
            xs.extend((west, east))
            ys.extend((south, north))
        if not coverage or not polygons:
            raise ValueError(f"{name}: mancano la copertura sorgente o le aree allagate")
        layers.append((name, url, bounds, coverage, polygons, excluded))
    left = np.floor(min(xs) / RESOLUTION) * RESOLUTION
    top = np.ceil(max(ys) / RESOLUTION) * RESOLUTION
    shape = (int(np.ceil((top - min(ys)) / RESOLUTION)), int(np.ceil((max(xs) - left) / RESOLUTION)))
    transform = from_origin(left, top, RESOLUTION, RESOLUTION)
    return layers, shape, transform


def radar_pixels(output, shape, transform):
    before, after = [], []
    for scene, arrays in ((BEFORE, before), (AFTER, after)):
        item = None
        for polarization in ("vv", "vh"):
            cache = output / f"{scene}_{polarization}_{RESOLUTION}m.npy"
            if not cache.exists():
                if item is None:
                    item = json.loads(fetch(STAC + scene))
                print(f"Lettura Sentinel-1 {scene[17:25]} · {polarization.upper()}", flush=True)
                url = planetary_computer.sign(item["assets"][polarization]["href"])
                try:
                    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="30",
                                      GDAL_HTTP_MAX_RETRY="1", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff,.tif"):
                        with rasterio.open(url) as source, WarpedVRT(
                            source, crs=CRS, transform=transform, width=shape[1], height=shape[0],
                            nodata=np.nan, resampling=Resampling.average,
                        ) as window:
                            linear = window.read(1)
                except rasterio.errors.RasterioError:
                    raise RuntimeError(f"Lettura raster fallita per {scene}/{polarization}") from None
                db = 10 * np.log10(np.where(linear > 0, linear, np.nan))
                np.save(cache, db)
            arrays.append(np.load(cache))
    pre, post = np.stack(before, axis=-1), np.stack(after, axis=-1)
    return np.concatenate((pre, post, post - pre), axis=-1)


def contextual_features(pixels):
    # Le medie locali attenuano il rumore granulare del radar su 90 e 270 m.
    features = [pixels]
    for width in (3, 9):
        valid = np.isfinite(pixels)
        size = (width, width, 1)
        support = uniform_filter(valid.astype(np.float32), size=size, mode="constant")
        mean = uniform_filter(np.where(valid, pixels, 0), size=size, mode="constant")
        features.append(np.divide(mean, support, where=support > 0,
                                  out=np.full_like(mean, np.nan)))
    return np.concatenate(features, axis=-1)


def labels(layers, shape, transform):
    def mask(geometries):
        if not geometries:
            return np.zeros(shape, dtype=bool)
        return rasterize(geometries, out_shape=shape, transform=transform).astype(bool)

    coverage = np.stack([mask(aoi) & mask(source) for _, _, aoi, source, _, _ in layers])
    nonoverlap = coverage.sum(axis=0) == 1
    return [
        (name, url, available & nonoverlap & ~mask(excluded), mask(flood))
        for (name, url, _, _, flood, excluded), available in zip(layers, coverage)
    ]


def threshold_at_best_f1(truth, score):
    precision, recall, thresholds = precision_recall_curve(truth, score)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, where=denominator > 0,
                   out=np.zeros_like(denominator))
    return float(thresholds[np.argmax(f1[:-1])])


def metrics(truth, score, threshold):
    prediction = score >= threshold
    intersection = np.count_nonzero(prediction & truth)
    return {
        "average_precision": float(average_precision_score(truth, score)),
        "roc_auc": float(roc_auc_score(truth, score)),
        "iou": float(intersection / np.count_nonzero(prediction | truth)),
        "precision": float(intersection / max(1, prediction.sum())),
        "recall": float(intersection / truth.sum()),
        "threshold": threshold,
    }


def map_font(size):
    for font in ("DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(font, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def save_map(path, name, test, reference, prediction):
    row, col = np.where(test)
    box = np.s_[row.min():row.max() + 1, col.min():col.max() + 1]
    rgb = np.full((*test[box].shape, 3), (248, 250, 252), dtype=np.uint8)
    rgb[test[box]] = (225, 232, 239)
    rgb[(test & reference & ~prediction)[box]] = (0, 94, 168)
    rgb[(test & ~reference & prediction)[box]] = (201, 88, 16)
    rgb[(test & reference & prediction)[box]] = (46, 125, 99)
    panel = Image.fromarray(rgb)
    scale = min(955 / panel.width, 680 / panel.height)
    panel = panel.resize((round(panel.width * scale), round(panel.height * scale)), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (996, panel.height + 146), (248, 250, 252))
    canvas.paste(panel, ((canvas.width - panel.width) // 2, 68))
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 12), f"{name} · 22 maggio 2023", fill="#183449", font=map_font(25))
    draw.text((20, 42), "Sentinel-1 · test con addestramento sulle altre due aree",
              fill="#314b60", font=map_font(16))
    legend = ((20, "#005ea8", "Solo Copernicus"), (230, "#c95810", "Solo classificatore"),
              (455, "#2e7d63", "Entrambi"), (635, "#e1e8ef", "Fondo valutato"))
    for x, color, label in legend:
        draw.rectangle((x, panel.height + 90, x + 17, panel.height + 107), fill=color)
        draw.text((x + 25, panel.height + 89), label, fill="#183449", font=map_font(16))
    draw.text((20, panel.height + 118), "© Unione europea, Copernicus EMSR664 · Sentinel-1 RTC · griglia a 30 m",
              fill="#314b60", font=map_font(14))
    canvas.save(path)


def evaluate(output, pixels, areas):
    valid = np.isfinite(pixels).all(axis=-1)
    contextual = contextual_features(pixels)
    raster = contextual.reshape(-1, contextual.shape[-1])
    folds = []
    rng = np.random.default_rng(42)
    for index, (name, url, covered, reference) in enumerate(areas):
        test = covered & valid
        outside_buffer = distance_transform_edt(~covered, sampling=RESOLUTION) >= BUFFER_METERS
        inputs, truth = [], []
        for other_index, (_, _, other_coverage, other_flood) in enumerate(areas):
            if other_index == index:
                continue
            candidates = np.flatnonzero(other_coverage & valid & outside_buffer)
            sample = rng.choice(candidates, size=min(150_000, candidates.size), replace=False)
            inputs.append(raster[sample])
            truth.append(other_flood.ravel()[sample])
        x_train, y_train = np.concatenate(inputs), np.concatenate(truth)
        x_test, y_test = contextual[test], reference[test]
        classifiers = {
            "delta_vv": (-x_train[:, 4], -x_test[:, 4]),
            "delta_vh": (-x_train[:, 5], -x_test[:, 5]),
        }
        for classifier, columns in (
            ("ml_pre_only", slice(0, 2)),
            ("ml_vv_vh", slice(0, 6)),
            ("ml_vv_vh_context", slice(None)),
        ):
            model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=42)
            model.fit(x_train[:, columns], y_train)
            classifiers[classifier] = (
                model.predict_proba(x_train[:, columns])[:, 1],
                model.predict_proba(x_test[:, columns])[:, 1],
            )
        fold = {
            "area": name,
            "copernicus_zip": url,
            "copernicus_source_utc": f"2023-05-22T{AREAS[index][4]}",
            "pixels_train": int(len(y_train)),
            "pixels_test": int(len(y_test)),
            "pixels_flood": int(y_test.sum()),
            "prevalence": float(y_test.mean()),
            "metrics": {},
        }
        for classifier, (train_score, test_score) in classifiers.items():
            threshold = threshold_at_best_f1(y_train, train_score)
            fold["metrics"][classifier] = metrics(y_test, test_score, threshold)
            if classifier == "ml_vv_vh":
                prediction = np.zeros(test.shape, dtype=bool)
                prediction[test] = test_score >= threshold
                save_map(output / f"aoi_{AREAS[index][0]}.png", name, test, reference, prediction)
        folds.append(fold)
        print(f"{name}: {fold['pixels_flood']:,}/{fold['pixels_test']:,} pixel allagati nel riferimento", flush=True)
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    layers, shape, transform = ems_layers(output)
    pixels = radar_pixels(output, shape, transform)
    folds = evaluate(output, pixels, labels(layers, shape, transform))
    macro_average = {
        classifier: {metric: mean(fold["metrics"][classifier][metric] for fold in folds)
                     for metric in ("average_precision", "roc_auc", "iou", "precision", "recall")}
        for classifier in folds[0]["metrics"]
    }
    report = {
        "scenes": {"before": STAC + BEFORE, "after": STAC + AFTER},
        "orbit": 95,
        "sentinel_source_utc": "2023-05-22T05:19:58Z",
        "reference": "© European Union, Copernicus Emergency Management Service",
        "purpose": "Single-event flood extent detection, with spatial holdouts and same-day optical reference",
        "pixel_size_m": RESOLUTION,
        "buffer_m": BUFFER_METERS,
        "threshold_selection": "F1 maximized on training areas only",
        "macro_average": macro_average,
        "folds": folds,
    }
    (output / "benchmark.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(output / "benchmark.json", flush=True)


if __name__ == "__main__":
    main()
