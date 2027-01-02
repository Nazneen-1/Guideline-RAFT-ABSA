"""5-Fold Cross-Validation & Statistical Significance Runner for Aspect-Contrastive RAFT.

Runs split_1..split_5 for No-RAG vs. Aspect-Contrastive RAFT (Guidelines-Only, k=3, drop=0.2),
skipping already-completed folds unless --force is set, and computes mean +/- std
plus paired Wilcoxon signed-rank and paired t-test p-values.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PY = sys.executable

# Fehle et al. (2026) Table A.10 defaults for EN-Rest ACSA Basic (and 50-sample fixed config)
REGIME_DEFAULTS = {
    0: {"lr": 3e-5, "r": 32, "alpha": 64, "epochs": 7},
    1000: {"lr": 3e-5, "r": 32, "alpha": 64, "epochs": 9},
    500: {"lr": 3e-5, "r": 32, "alpha": 64, "epochs": 7},
    50: {"lr": 3e-4, "r": 8, "alpha": 8, "epochs": 10},
}


def run_cmd(cmd):
    print("\n>>>", " ".join(cmd))
    res = subprocess.run(cmd, cwd=REPO_ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {' '.join(cmd)}")


def load_summary(dataset, task, split, lr_setting, tag):
    path = os.path.join(
        REPO_ROOT,
        "outputs",
        "aspect_contrastive_raft",
        "evals",
        f"{dataset}_{task}_split{split}_lr{lr_setting}_{tag}_summary.json",
    )
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main():
    parser = argparse.ArgumentParser(description="Run 5-fold CV for Aspect-Contrastive RAFT.")
    parser.add_argument("--dataset", type=str, default="rest-16", choices=["rest-16", "GERestaurant"])
    parser.add_argument("--task", type=str, default="acsa", choices=["acsa", "tasd"])
    parser.add_argument("--lang", type=str, default="en")
    parser.add_argument("--low_resource_setting", type=int, default=0, choices=[0, 1000, 500, 50])
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--retrieval_dropout", type=float, default=0.2)
    parser.add_argument("--retriever_model", type=str, default=None, help="Optional SentenceTransformer model name.")
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Random seeds (e.g. 42 100 202 for multi-seed 50-sample CV).")
    parser.add_argument("--force", action="store_true", help="Re-run even if summary JSON already exists.")
    parser.add_argument("--aggregate_only", action="store_true", help="Only aggregate existing fold summaries.")
    args = parser.parse_args()

    if len(set(args.seeds)) != len(args.seeds) or len(set(args.splits)) != len(args.splits):
        parser.error("Each seed and split must be unique.")
    if not set(args.splits) <= set(range(1, 6)):
        parser.error("Use split numbers 1 through 5.")
    if args.retriever_model is None:
        args.retriever_model = (
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            if args.dataset == "GERestaurant"
            else "BAAI/bge-base-en-v1.5"
        )

    hp = REGIME_DEFAULTS[args.low_resource_setting]
    lr_str = str(args.low_resource_setting)
    base_no_rag_tag = "no_rag" if args.low_resource_setting == 0 else f"no_rag_{lr_str}"
    base_raft_tag = (
        f"raft_k{args.top_k}_toperr0"
        if args.low_resource_setting == 0
        else f"raft_k{args.top_k}_toperr0_{lr_str}"
    )

    if not args.aggregate_only:
        for seed in args.seeds:
            seed_suffix = "" if seed == 42 else f"_s{seed}"
            no_rag_tag = f"{base_no_rag_tag}{seed_suffix}"
            raft_tag = f"{base_raft_tag}{seed_suffix}"

            for sp in args.splits:
                # 1. No-RAG
                if args.force or load_summary(args.dataset, args.task, sp, args.low_resource_setting, no_rag_tag) is None:
                    adapter_no_rag = os.path.join(
                        REPO_ROOT, "models", "aspect_contrastive_raft", f"{args.dataset}_{args.task}_split{sp}_lr{lr_str}_no_rag{seed_suffix}"
                    )
                    if args.force or not os.path.exists(os.path.join(adapter_no_rag, "adapter_config.json")):
                        run_cmd([
                            PY, "scripts/train_raft.py",
                            "--dataset", args.dataset, "--task", args.task, "--lang", args.lang,
                            "--split", str(sp), "--low_resource_setting", lr_str,
                            "--no_rag", "--seed", str(seed),
                            "--learning_rate", str(hp["lr"]), "--lora_r", str(hp["r"]),
                            "--lora_alpha", str(hp["alpha"]), "--epochs", str(hp["epochs"]),
                        ])
                    run_cmd([
                        PY, "scripts/eval_raft.py",
                        "--dataset", args.dataset, "--task", args.task, "--lang", args.lang,
                        "--split", str(sp), "--low_resource_setting", lr_str,
                        "--no_rag", "--seed", str(seed), "--adapter_dir", adapter_no_rag, "--tag", no_rag_tag,
                    ])
                else:
                    print(f"[SKIP] Found existing No-RAG summary for split {sp} (seed {seed})")

                # 2. Retriever + Aspect-Contrastive RAFT
                if args.force or load_summary(args.dataset, args.task, sp, args.low_resource_setting, raft_tag) is None:
                    ret_dir = os.path.join(
                        REPO_ROOT, "outputs", "aspect_contrastive_raft", f"retriever_{args.dataset}_split{sp}_lr{lr_str}{seed_suffix}"
                    )
                    if args.force or not os.path.exists(ret_dir):
                        run_cmd([
                            PY, "scripts/benchmark_aspect_retriever.py",
                            "--dataset", args.dataset, "--task", args.task,
                            "--split", str(sp), "--low_resource_setting", lr_str,
                            "--model_name", args.retriever_model,
                            "--seed", str(seed), "--top_k", str(args.top_k),
                        ])
                    adapter_raft = os.path.join(
                        REPO_ROOT,
                        "models",
                        "aspect_contrastive_raft",
                        f"{args.dataset}_{args.task}_split{sp}_lr{lr_str}_raft_k{args.top_k}_drop{args.retrieval_dropout}{seed_suffix}",
                    )
                    if args.force or not os.path.exists(os.path.join(adapter_raft, "adapter_config.json")):
                        run_cmd([
                            PY, "scripts/train_raft.py",
                            "--dataset", args.dataset, "--task", args.task, "--lang", args.lang,
                            "--split", str(sp), "--low_resource_setting", lr_str,
                            "--top_k", str(args.top_k), "--top_err", "0",
                            "--retrieval_dropout", str(args.retrieval_dropout),
                            "--seed", str(seed),
                            "--learning_rate", str(hp["lr"]), "--lora_r", str(hp["r"]),
                            "--lora_alpha", str(hp["alpha"]), "--epochs", str(hp["epochs"]),
                        ])
                    run_cmd([
                        PY, "scripts/eval_raft.py",
                        "--dataset", args.dataset, "--task", args.task, "--lang", args.lang,
                        "--split", str(sp), "--low_resource_setting", lr_str,
                        "--seed", str(seed), "--adapter_dir", adapter_raft,
                        "--top_k", str(args.top_k), "--top_err", "0", "--tag", raft_tag,
                    ])
                else:
                    print(f"[SKIP] Found existing RAFT summary for split {sp} (seed {seed})")

    # Aggregate results across completed folds & seeds
    rows = []
    for seed in args.seeds:
        seed_suffix = "" if seed == 42 else f"_s{seed}"
        no_rag_tag = f"{base_no_rag_tag}{seed_suffix}"
        raft_tag = f"{base_raft_tag}{seed_suffix}"
        for sp in args.splits:
            s_nr = load_summary(args.dataset, args.task, sp, args.low_resource_setting, no_rag_tag)
            s_rf = load_summary(args.dataset, args.task, sp, args.low_resource_setting, raft_tag)
            if s_nr and s_rf:
                rows.append({
                    "seed": seed,
                    "split": sp,
                    "no_rag_micro_f1": s_nr["micro_f1"] * 100.0,
                    "raft_micro_f1": s_rf["micro_f1"] * 100.0,
                    "delta_micro_f1": (s_rf["micro_f1"] - s_nr["micro_f1"]) * 100.0,
                    "no_rag_macro_f1": s_nr["macro_f1"] * 100.0,
                    "raft_macro_f1": s_rf["macro_f1"] * 100.0,
                    "delta_macro_f1": (s_rf["macro_f1"] - s_nr["macro_f1"]) * 100.0,
                    "no_rag_time_s": s_nr["total_seconds"],
                    "raft_time_s": s_rf["total_seconds"],
                })

    expected = len(args.seeds) * len(args.splits)
    if len(rows) != expected:
        raise RuntimeError(f"Found {len(rows)} of {expected} pairs. Refusing to publish partial statistics.")

    df = pd.DataFrame(rows)
    print("\n" + "=" * 72)
    print(f"CV RESULTS ({args.dataset} | {args.task} | lr_setting={args.low_resource_setting})")
    print("=" * 72)
    print(df.to_string(index=False))

    stats = {
        "n_folds": len(df),
        "no_rag_micro_mean": round(float(df["no_rag_micro_f1"].mean()), 2),
        "no_rag_micro_std": round(float(df["no_rag_micro_f1"].std(ddof=1)) if len(df) > 1 else 0.0, 2),
        "raft_micro_mean": round(float(df["raft_micro_f1"].mean()), 2),
        "raft_micro_std": round(float(df["raft_micro_f1"].std(ddof=1)) if len(df) > 1 else 0.0, 2),
        "delta_micro_mean": round(float(df["delta_micro_f1"].mean()), 2),
        "no_rag_macro_mean": round(float(df["no_rag_macro_f1"].mean()), 2),
        "no_rag_macro_std": round(float(df["no_rag_macro_f1"].std(ddof=1)) if len(df) > 1 else 0.0, 2),
        "raft_macro_mean": round(float(df["raft_macro_f1"].mean()), 2),
        "raft_macro_std": round(float(df["raft_macro_f1"].std(ddof=1)) if len(df) > 1 else 0.0, 2),
        "delta_macro_mean": round(float(df["delta_macro_f1"].mean()), 2),
    }

    if len(df) >= 2:
        try:
            _, p_w_micro = wilcoxon(df["raft_micro_f1"], df["no_rag_micro_f1"])
            _, p_w_macro = wilcoxon(df["raft_macro_f1"], df["no_rag_macro_f1"])
            stats["wilcoxon_p_micro"] = round(float(p_w_micro), 4)
            stats["wilcoxon_p_macro"] = round(float(p_w_macro), 4)
        except Exception as e:
            stats["wilcoxon_error"] = str(e)
        _, p_t_micro = ttest_rel(df["raft_micro_f1"], df["no_rag_micro_f1"])
        _, p_t_macro = ttest_rel(df["raft_macro_f1"], df["no_rag_macro_f1"])
        stats["paired_t_p_micro"] = round(float(p_t_micro), 4)
        stats["paired_t_p_macro"] = round(float(p_t_macro), 4)

    print("\nAggregate Stats:", json.dumps(stats, indent=2))

    out_dir = os.path.join(REPO_ROOT, "outputs", "aspect_contrastive_raft")
    ms_tag = f"_s{len(args.seeds)}" if len(args.seeds) > 1 else ""
    df.to_csv(os.path.join(out_dir, f"cv_folds_{args.dataset}_{args.task}_lr{lr_str}{ms_tag}.csv"), index=False)
    with open(os.path.join(out_dir, f"cv_summary_{args.dataset}_{args.task}_lr{lr_str}{ms_tag}.json"), "w") as f:
        json.dump({"folds": rows, "aggregate": stats}, f, indent=2)


if __name__ == "__main__":
    main()
