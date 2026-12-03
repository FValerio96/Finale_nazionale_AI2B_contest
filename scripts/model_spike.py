"""M0 · Prova di fattibilità del modello di suscettibilità (guida §4).

Versione rapida di M1–M4 sul GeoPackage prodotto da `prepare`: stessi blocchi di 10 km,
stessi 5 fold con margine di 1 km, stesse quattro baseline e stesse soglie del modello finale,
con meno punti. Scrive data/processed/emilia-romagna/model_spike.json.

    uv run --locked python scripts/model_spike.py --download
"""
import argparse
from pathlib import Path

from finale_nazionale_ai2b_contest.flood_model.train import SEED, run

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--data-dir", type=Path, default=Path("data"))
parser.add_argument("--samples", type=int, default=10_000)
parser.add_argument("--seed", type=int, default=SEED)
parser.add_argument("--download", action="store_true", help="Scarica le tile DEM mancanti")
args = parser.parse_args()
print(run(args.data_dir, samples=args.samples, seed=args.seed, download=args.download, spike=True))
