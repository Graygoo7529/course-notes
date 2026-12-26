"""Fetch only the pinned LightGCN sources and the two official splits."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REVISION = "da8655ef0b331e5fb2b6e5ceb05756b2f8c8aa05"
ROOT = Path(__file__).resolve().parents[1]


def fetch(line: str) -> str:
    oid, name = line.split()
    dest = ROOT / "upstream" / name
    if name.startswith("dataset/"):
        dest = ROOT / "data" / name.removeprefix("dataset/")
    if dest.exists():
        raw = dest.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/geon0325/NT-SSM/{REVISION}/{name}"
        with urlopen(url, timeout=60) as response:
            raw = response.read()
    digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if digest != oid:
        raise ValueError(f"{dest} does not match upstream {REVISION}; not overwriting")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    return f"{name}: {len(raw)} bytes verified"


if __name__ == "__main__":
    manifest = ROOT / "configs/upstream.txt"
    with ThreadPoolExecutor(max_workers=5) as pool:
        for item in pool.map(fetch, manifest.read_text().splitlines()):
            print(item)
