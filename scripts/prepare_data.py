"""Fetch or copy the pinned restaurant splits and verify normalized SHA-256."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REV = "ccb7736e971c5999a09489de79cdbe1d1b265068"
BASE = f"https://raw.githubusercontent.com/JakobFehle/Fine-Tuning-LLMs-for-ABSA/{REV}/data/"


def fetch(name):
    for attempt in range(3):
        try:
            with urlopen(BASE + name, timeout=45) as response:
                return response.read()
        except OSError as exc:
            if attempt == 2:
                raise RuntimeError(f"Cannot fetch {name}. Retry or supply a local data directory.") from exc
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="Authorized upstream data directory")
    parser.add_argument("--download", action="store_true", help="Fetch missing files from the pinned upstream revision")
    args = parser.parse_args()
    if args.download and args.source:
        parser.error("Choose either --download or a local directory.")
    manifest = json.loads((ROOT / "data_manifest.json").read_bytes())

    # Resolve Windows paths before workers create files in shared directories.
    data_root = DATA.resolve()
    for name in manifest:
        dest = DATA / name
        if not dest.resolve().is_relative_to(data_root) or dest.suffix != ".tsv":
            raise ValueError(name)
    if args.source or args.download:
        for parent in {(DATA / name).parent for name in manifest}:
            parent.mkdir(parents=True, exist_ok=True)

    def prepare(name):
        dest = DATA / name
        if dest.exists():
            raw = dest.read_bytes()
        elif args.download:
            raw = fetch(name)
        elif args.source:
            raw = (args.source / name).read_bytes()
        else:
            raise FileNotFoundError(f"Missing {name}. Run scripts/prepare_data.py --download or supply a directory.")
        if hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != manifest[name]:
            raise ValueError(f"Checksum mismatch for {name}. No overwrite performed.")
        if not dest.exists():
            with dest.open("xb") as out:
                out.write(raw)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(prepare, manifest))
    print(f"Verified {len(manifest)} TSVs")


if __name__ == "__main__":
    main()
