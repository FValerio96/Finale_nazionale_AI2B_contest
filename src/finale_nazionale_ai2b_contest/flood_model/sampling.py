"""Etichette, blocchi spaziali e fold (M2)."""
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from sklearn.model_selection import GroupKFold

METRIC_CRS = "EPSG:32632"
BLOCK_M = 10_000
MARGIN_M = 1_000
N_FOLDS = 5


@dataclass
class LabelLayers:
    coverage: dict  # activation -> unione della copertura valutabile (EPSG:32632)
    flooded: dict  # activation -> array di poligoni Flooded area
    traces: dict  # activation -> array di poligoni Flood trace

    @property
    def domain(self):
        return shapely.union_all(list(self.coverage.values()))


def read_label_layers(package: Path) -> LabelLayers:
    coverage = gpd.read_file(package, layer="ems_coverage", columns=["snapshot_id"]).to_crs(METRIC_CRS)
    floods = gpd.read_file(package, layer="ems_floods", columns=["snapshot_id", "class"]).to_crs(METRIC_CRS)
    # La riproiezione può rendere non valide alcune geometrie: si riparano prima delle unioni.
    coverage["geometry"] = coverage.geometry.make_valid()
    floods["geometry"] = floods.geometry.make_valid()
    coverage["activation"] = coverage["snapshot_id"].str.split("-").str[0]
    floods["activation"] = floods["snapshot_id"].str.split("-").str[0]
    activations = sorted(coverage["activation"].unique())
    return LabelLayers(
        coverage={a: shapely.make_valid(coverage.loc[coverage["activation"].eq(a)].geometry.union_all()) for a in activations},
        flooded={a: floods.loc[floods["activation"].eq(a) & floods["class"].eq("flooded_area")].geometry.to_numpy() for a in activations},
        traces={a: floods.loc[floods["activation"].eq(a) & floods["class"].eq("flood_trace")].geometry.to_numpy() for a in activations},
    )


def random_points(domain, count: int, seed: int) -> np.ndarray:
    """Punti uniformi nell'unione della copertura: un punto vale una volta anche dove i prodotti si sovrappongono."""
    rng = np.random.default_rng(seed)
    minx, miny, maxx, maxy = domain.bounds
    shapely.prepare(domain)
    found = []
    total = 0
    while total < count:
        x = rng.uniform(minx, maxx, count * 3)
        y = rng.uniform(miny, maxy, count * 3)
        keep = shapely.contains_xy(domain, x, y)
        found.append(np.column_stack([x[keep], y[keep]]))
        total += int(keep.sum())
    return np.concatenate(found)[:count]


def hit(points: np.ndarray, polygons: np.ndarray) -> np.ndarray:
    if len(polygons) == 0:
        return np.zeros(len(points), dtype=bool)
    tree = shapely.STRtree(polygons)
    indices, _ = tree.query(points, predicate="intersects")
    mask = np.zeros(len(points), dtype=bool)
    mask[indices] = True
    return mask


def label_points(xy: np.ndarray, layers: LabelLayers) -> pd.DataFrame:
    """Etichetta 1 = Flooded area in qualsiasi prodotto; 0 = in copertura senza allagamento; solo traccia = esclusi."""
    points = shapely.points(xy)
    frame = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1]})
    flooded_any = np.zeros(len(xy), dtype=bool)
    trace_any = np.zeros(len(xy), dtype=bool)
    for activation in layers.coverage:
        covered = shapely.contains_xy(layers.coverage[activation], xy[:, 0], xy[:, 1])
        flooded = hit(points, layers.flooded[activation])
        trace = hit(points, layers.traces[activation])
        frame[f"in_{activation}"] = covered
        # Etichetta per evento, usata solo dal controllo fra eventi.
        frame[f"label_{activation}"] = np.where(flooded, 1, np.where(trace, -1, np.where(covered, 0, -2)))
        flooded_any |= flooded
        trace_any |= trace
    frame["label"] = np.where(flooded_any, 1, np.where(trace_any, -1, 0))
    frame["block"] = [f"{int(x // BLOCK_M)}_{int(y // BLOCK_M)}" for x, y in xy]
    return frame


def spatial_folds(frame: pd.DataFrame, n_folds: int = N_FOLDS, margin: float = MARGIN_M) -> list[dict]:
    """GroupKFold sui blocchi di 10 km; dal training si tolgono i punti entro `margin` dai blocchi di test."""
    groups = frame["block"].to_numpy()
    folds = []
    splitter = GroupKFold(n_splits=n_folds)
    for number, (train_index, test_index) in enumerate(splitter.split(frame, groups=groups)):
        test_blocks = sorted(set(groups[test_index]))
        squares = np.array([[int(v) * BLOCK_M for v in block.split("_")] for block in test_blocks], dtype=float)
        x = frame["x"].to_numpy()[train_index]
        y = frame["y"].to_numpy()[train_index]
        dx = np.maximum.reduce([squares[:, 0][None, :] - x[:, None], np.zeros((len(x), len(squares))), x[:, None] - (squares[:, 0] + BLOCK_M)[None, :]])
        dy = np.maximum.reduce([squares[:, 1][None, :] - y[:, None], np.zeros((len(y), len(squares))), y[:, None] - (squares[:, 1] + BLOCK_M)[None, :]])
        distance = np.hypot(dx, dy).min(axis=1)
        kept = train_index[distance >= margin]
        folds.append({
            "fold": number,
            "train_index": kept,
            "test_index": test_index,
            "test_blocks": test_blocks,
            "removed_by_margin": int(len(train_index) - len(kept)),
        })
    return folds
