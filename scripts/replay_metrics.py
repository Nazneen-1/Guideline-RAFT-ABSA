"""Recompute saved cross-validation statistics without loading any models."""
import contextlib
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
        actual = json.loads((out / path.name).read_bytes())
        if actual["aggregate"] != saved["aggregate"]:
            raise ValueError((path.name, actual["aggregate"], saved["aggregate"]))
        if len(saved["folds"]) != len(actual["folds"]):
            raise ValueError(path.name)
        for a, b in zip(actual["folds"], saved["folds"]):
            if any(a[k] != v for k, v in b.items()):
                raise ValueError((path.name, a, b))
        print("Matched", path.name)
