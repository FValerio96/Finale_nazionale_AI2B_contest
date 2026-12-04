import json
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def download_missing(url: str, target: Path) -> None:
    if target.is_file():
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete_on_close=False) as temporary:
        with urlopen(url, timeout=60) as response:
            while chunk := response.read(1024 * 1024):
                temporary.write(chunk)
        temporary.close()
        Path(temporary.name).replace(target)


def source_file(path: Path, data_dir: Path) -> dict:
    with path.open("rb") as source:
        checksum = file_digest(source, "sha256").hexdigest()
    return {"file": path.relative_to(data_dir).as_posix(), "sha256": checksum}


def write_json(path: Path, payload: dict) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False) as temporary:
        json.dump(payload, temporary, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.write("\n")
        temporary.close()
        Path(temporary.name).replace(path)
