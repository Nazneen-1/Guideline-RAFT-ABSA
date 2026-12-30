"""Recompute saved cross-validation statistics without loading any models."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile

import run_approach_b_cv as cv

metrics = Path(__file__).resolve().parents[1] / "metrics"
with tempfile.TemporaryDirectory(dir=metrics.parent) as tmp:
    cv.REPO_ROOT = tmp
    out = Path(tmp) / "results/approach_b"
    for name, value in json.loads((metrics / "reference.json").read_text()).items():
        source = (metrics.parent / "results/reference" / name).resolve()
        if not source.is_relative_to((metrics.parent / "results/reference").resolve()):
            raise ValueError(name)
        actual = source.read_text(encoding="utf8") if source.suffix == ".csv" else json.loads(source.read_bytes())
        if actual != value:
            raise ValueError(f"Published file differs from metrics/reference.json: {name}")
        dest = (out / name).resolve()
        if not dest.is_relative_to(out.resolve()):
            raise ValueError(name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf8")
    for path in sorted(metrics.glob("cv_summary_*.json")):
        _, _, dataset, task, regime, *extra = path.stem.split("_")
        args = ["--aggregate_only", "--dataset", dataset, "--task", task,
                "--low_resource_setting", regime[2:]]
        if extra:
            args += ["--seeds", *{"s2": ["42", "100"], "s3": ["42", "100", "202"]}[extra[0]]]
        sys.argv = ["run_approach_b_cv.py", *args]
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
