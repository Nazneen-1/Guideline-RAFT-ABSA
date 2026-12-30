"""Copy authorized TSVs only after comparing with the reference split hashes."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / "data_manifest.json").read_text())
source = Path(sys.argv[1]) if len(sys.argv) == 2 else root / "data"
for name, expected in manifest.items():
    raw = (source / name).read_bytes()
    if hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != expected:
        raise ValueError(f"Different dataset file: {name}")
    dest = root / "data" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with dest.open("xb") as out:
            out.write(raw)
    elif dest.read_bytes().replace(b"\r\n", b"\n") != raw.replace(b"\r\n", b"\n"):
        raise ValueError(f"Refusing to overwrite {dest}")
print(f"Verified {len(manifest)} TSVs")
