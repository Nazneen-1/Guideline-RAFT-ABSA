"""Plan or execute the ACSA comparisons from the repository root."""
import argparse
from pathlib import Path
import subprocess
import sys
from run_approach_b_cv import REGIME_DEFAULTS

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("suite", choices=["cv", "official", "ablations"])
parser.add_argument("--execute", action="store_true")
args = parser.parse_args()


def run(name, *options):
    cmd = [sys.executable, f"scripts/{name}.py", *map(str, options)]
    print(subprocess.list2cmdline(cmd), flush=True)
    if args.execute:
        subprocess.run(cmd, cwd=root, check=True)


if args.execute and args.suite != "official":
    marker = root / "results/approach_b/.suite"
    if marker.exists() and marker.read_text() != args.suite:
        raise SystemExit("Use separate working copies for CV and ablations.")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(args.suite)

for ds, lang, encoder in [
    ("rest-16", "en", "BAAI/bge-base-en-v1.5"),
    ("GERestaurant", "en", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
]:
    if args.suite == "ablations" and ds != "rest-16":
        continue
    base = ["--dataset", ds, "--lang", lang]
    run("build_approach_b_memory", *base, "--guidelines_only")
    if args.suite == "cv":
        for n in (0, 500, 50):
            run("run_approach_b_cv", *base, "--low_resource_setting", n)
        if ds == "rest-16":
            for seeds in [(42, 100), (42, 100, 202)]:
                run("run_approach_b_cv", *base, "--low_resource_setting", 50, "--seeds", *seeds)
        continue

    official = args.suite == "official"
    if not official:
        if args.execute and any((root / "models/approach_b").glob("rest-16_acsa_split1_*")):
            raise SystemExit("Use a separate clean copy for ablations to protect CV adapters.")
        run("build_approach_b_memory", *base, "--split", 0)
    split = ["--original_split"] if official else ["--split", 1]
    for n in ([0, 50] if official else [0, 50, 500]):
        hp = REGIME_DEFAULTS[n]
        if ds == "GERestaurant" and n == 0:
            hp = dict(lr=3e-5, r=8, alpha=16, epochs=8)
        subset = [*split, "--low_resource_setting", n]
        common = [*base, *subset, "--top_err", 2 if not official and not n else 0]
        run("benchmark_approach_b_retriever", "--dataset", ds, *subset,
            "--model_name", encoder, *(["--class_balanced"] if not official and n else []))
        prefix = ("orig_lr50" if n else "orig") if official else f"split1_lr{n}"
        for mode in (["no_rag", "raft"] if official or not n else ["raft"]):
            flags = ["--no_rag"] if mode == "no_rag" else []
            run("train_approach_b_raft", *common, *flags, "--learning_rate", hp["lr"],
                "--lora_r", hp["r"], "--lora_alpha", hp["alpha"], "--epochs", hp["epochs"])
            suffix = "no_rag" if flags else "raft_k3_drop0.2"
            adapter = f"models/approach_b/{ds}_acsa_{prefix}_{suffix}"
            tag = f"{mode}_orig_{n or 'full'}" if official else (
                f"raft_k3_toperr0_{n}_bal" if n else ("inference_only_rag" if flags else "raft_k3_drop02"))
            run("eval_approach_b_raft", *common, *(flags if official else []),
                "--adapter_dir", adapter, "--tag", tag)
