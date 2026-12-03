import tomllib
from functools import lru_cache
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[2] / "config" / "scoring.toml"


@lru_cache(maxsize=4)
def scoring_config(path: Path = DEFAULT) -> dict:
    with path.open("rb") as source:
        return tomllib.load(source)
