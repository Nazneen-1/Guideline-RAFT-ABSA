"""Check all paired English 40-row runs and summarize repeated folds."""
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean

published = Path(__file__).resolve().parents[1] / "results/aspect_contrastive_raft"
root = published / "cross_validation"
rows = json.loads((root / "cv_summary_rest-16_acsa_lr50_s3.json").read_bytes())["folds"]
seeds = (42, 100, 202)
folds = range(1, 6)
pairs = {(row["seed"], row["split"]): row for row in rows}
if len(rows) != 15 or set(pairs) != set(product(seeds, folds)):
    raise ValueError("Expected all 15 distinct seed and fold pairs")
with (root / "cv_folds_rest-16_acsa_lr50_s3.csv").open(newline="") as f:
    if [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)] != rows:
        raise ValueError("The published CSV differs from the fold summary")

for (seed, fold), row in pairs.items():
    suffix = "" if seed == 42 else f"_s{seed}"
    bench = json.loads((published / "retriever_benchmarks" / f"retriever_benchmark_rest-16_split{fold}_lr50{suffix}.json").read_bytes())
    if not 0 <= bench["aspect_contrastive_ft"]["Recall@3"] <= 1:
        raise ValueError((seed, fold, "invalid recall"))
    for method, tag in [("no_rag", "no_rag_50"), ("raft", "raft_k3_toperr0_50")]:
        prefix = f"rest-16_acsa_split{fold}_lr50_{tag}{suffix}"
        summary = json.loads((published / "evaluations" / (prefix + "_summary.json")).read_bytes())
        with (published / "evaluations" / (prefix + "_metrics.csv")).open(encoding="utf8", newline="") as handle:
            table = {r[""]: r for r in csv.DictReader(handle)}
        if (summary["split"], summary["tag"], summary["eval_samples"]) != (
                fold, tag + suffix, 284 if fold < 3 else 285):
            raise ValueError(prefix)
        for metric in ("micro", "macro"):
            score = float(table[metric.title() + "-AVG"]["f1"])
            if score != summary[metric + "_f1"] or score * 100 != row[f"{method}_{metric}_f1"]:
                raise ValueError((prefix, metric))

for metric in ("micro", "macro"):
    print(metric, "seed, baseline, RAFT, change, wins")
    for seed in (*seeds, "all"):
        group = [r for r in rows if seed == "all" or r["seed"] == seed]
        scores = [mean(r[f"{key}_{metric}_f1"] for r in group)
                  for key in ("no_rag", "raft", "delta")]
        print(seed, *(f"{v:.2f}" for v in scores), sum(r[f"delta_{metric}_f1"] > 0 for r in group))
    changes = [mean(pairs[s, f][f"delta_{metric}_f1"] for s in seeds) for f in folds]
    print("Seed-averaged changes by fold", *(f"{v:.2f}" for v in changes))
