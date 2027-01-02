"""Recompute saved cross-validation statistics without loading any models."""
import contextlib
import csv
import io
import hashlib
import shutil
import json
from pathlib import Path
import sys
import tempfile

import run_raft_cv as cv

root = Path(__file__).resolve().parents[1]
published = root / "results/aspect_contrastive_raft"
metrics = published / "cross_validation"
checksums = json.loads((published / "checksums.json").read_bytes())
files = {p.relative_to(published).as_posix(): p for p in published.glob("*/*")
         if p.suffix in (".csv", ".json")}
if files.keys() != checksums.keys():
    raise ValueError(f"Unexpected or missing files: {files.keys() ^ checksums.keys()}")
for name, path in files.items():
    if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != checksums[name]:
        raise ValueError(f"Changed published result: {name}")
print(f"Verified {len(files)} published files")
with tempfile.TemporaryDirectory(dir=root) as tmp:
    cv.REPO_ROOT = tmp
    out = Path(tmp) / "outputs/aspect_contrastive_raft"
    shutil.copytree(published / "evaluations", out / "evals")
    for path in sorted(metrics.glob("cv_summary_*.json")):
        _, _, dataset, task, regime, *extra = path.stem.split("_")
        args = ["--aggregate_only", "--dataset", dataset, "--task", task,
                "--low_resource_setting", regime[2:]]
        if extra:
            args += ["--seeds", *{"s2": ["42", "100"], "s3": ["42", "100", "202"]}[extra[0]]]
        sys.argv = ["run_raft_cv.py", *args]
        with contextlib.redirect_stdout(io.StringIO()):
            cv.main()
        saved = json.loads(path.read_bytes())
        table = path.with_name(path.name.replace("cv_summary_", "cv_folds_")).with_suffix(".csv")
        with table.open(encoding="utf8", newline="") as handle:
            rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
        if rows != saved["folds"]:
            raise ValueError(f"Paired scores differ from {path.name}: {table.name}")
        actual = json.loads((out / path.name).read_bytes())
        if actual["aggregate"] != saved["aggregate"]:
            raise ValueError((path.name, actual["aggregate"], saved["aggregate"]))
        if len(saved["folds"]) != len(actual["folds"]):
            raise ValueError(path.name)
        for a, b in zip(actual["folds"], saved["folds"]):
            if any(a[k] != v for k, v in b.items()):
                raise ValueError((path.name, a, b))
        print("Matched", path.name)
