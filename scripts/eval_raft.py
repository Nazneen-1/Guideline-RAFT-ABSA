"""Step 4 of Aspect-Contrastive RAFT: Evaluate No-RAG, Inference-Only RAG, or RAFT adapter.

Uses Windows-native transformers + peft with proper EOS stopping and first-']' parsing.
Reports Micro-F1, Macro-F1, per-category F1, unparsed/empty counts, and latency.
"""

import argparse
import json
import os
import sys
import time

import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from aspect_contrastive_utils import (
    AspectRetriever,
    build_base_prompts,
    clean_first_list_boundary,
    inject_retrieved_references,
    load_raft_dataset,
)
from utils.evaluation import convertLabels, createResults, extractAspects


def main():
    parser = argparse.ArgumentParser(description="Evaluate Aspect-Contrastive RAFT / baseline models.")
    parser.add_argument("--dataset", type=str, default="rest-16", choices=["rest-16", "GERestaurant"])
    parser.add_argument("--task", type=str, default="acsa", choices=["acsa", "tasd"])
    parser.add_argument("--lang", type=str, default="en")
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--low_resource_setting", type=int, default=0)
    parser.add_argument("--original_split", action="store_true")
    parser.add_argument("--adapter_dir", type=str, required=True)
    parser.add_argument("--base_model", type=str, default="unsloth/llama-3-8b-bnb-4bit")
    parser.add_argument("--no_rag", action="store_true", help="Evaluate without ### Retrieved References: block.")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--top_err", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="raft")
    args = parser.parse_args()

    set_seed(args.seed)

    df_train, df_eval, label_space = load_raft_dataset(
        os.path.join(REPO_ROOT, "data"),
        args.dataset,
        args.low_resource_setting,
        args.task,
        args.split,
        original_split=args.original_split,
        seed=args.seed,
    )
    _, base_prompts_eval, gt_strings = build_base_prompts(
        df_train, df_eval, args.dataset, args.task, args.lang
    )
    eval_texts = [str(t) for t in df_eval["text"].tolist()]

    retrieval_sec = 0.0
    if args.no_rag:
        retrieved_blocks = [None] * len(eval_texts)
    else:
        ab_dir = os.path.join(REPO_ROOT, "outputs", "aspect_contrastive_raft")
        split_ret_tag = "orig" if args.original_split else f"split{args.split}"
        seed_suffix = "" if args.seed == 42 else f"_s{args.seed}"
        retriever_dir = os.path.join(
            ab_dir, f"retriever_{args.dataset}_{split_ret_tag}_lr{args.low_resource_setting}{seed_suffix}"
        )
        if not os.path.exists(retriever_dir):
            raise FileNotFoundError(f"Train the matching retriever first: {retriever_dir}")
        guideline_path = os.path.join(ab_dir, f"guideline_memory_{args.dataset}_{args.task}.json")
        if not os.path.isfile(guideline_path):
            guideline_path = os.path.join(REPO_ROOT, "results", "aspect_contrastive_raft", "guidelines", os.path.basename(guideline_path))
        error_mem_path = os.path.join(ab_dir, f"error_memory_{args.dataset}_{args.task}_split0_lr0.jsonl")

        if args.top_err and not os.path.isfile(error_mem_path):
            raise FileNotFoundError("Build the validation error memory first or use --top_err 0 for guidelines only.")
        retriever = AspectRetriever(retriever_dir, guideline_path, error_mem_path if args.top_err else None)
        t_ret = time.time()
        retrieved_blocks = retriever.retrieve_batch(eval_texts, top_k=args.top_k, top_err=args.top_err)
        retrieval_sec = round(time.time() - t_ret, 2)
        del retriever
        torch.cuda.empty_cache()

    prompts_eval = [
        inject_retrieved_references(p, blk)
        for p, blk in zip(base_prompts_eval, retrieved_blocks)
    ]

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    model.eval()

    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    eos_ids = [tokenizer.eos_token_id]
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id not in eos_ids:
        eos_ids.append(eot_id)

    preds_raw = []
    t_inf = time.time()
    for i in tqdm(range(0, len(prompts_eval), args.batch_size), desc=f"Eval ({args.tag})"):
        batch = prompts_eval[i : i + args.batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to("cuda")
        input_width = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
            )
        for tok_seq in out:
            gen_toks = tok_seq[input_width:]
            completion = tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
            preds_raw.append(clean_first_list_boundary(completion))
    inference_sec = round(time.time() - t_inf, 2)

    gold_aspects = [extractAspects(gt, args.task, False) for gt in gt_strings]
    pred_aspects = [extractAspects(pr, args.task, False, evaluation=True) for pr in preds_raw]
    gold_labels, _ = convertLabels(gold_aspects, args.task, label_space)
    pred_labels, false_preds = convertLabels(pred_aspects, args.task, label_space)

    results_asp, results_asp_pol, results_pairs, results_pol, results_phrases = createResults(
        pred_labels, gold_labels, label_space, args.task
    )
    active = results_asp_pol or results_phrases or results_asp or results_pairs or results_pol
    df_metrics = pd.DataFrame.from_dict(active).transpose()

    print("\n" + "=" * 72)
    print(f"ASPECT-CONTRASTIVE RAFT EVAL RESULTS [{args.tag}]")
    print("=" * 72)
    print(df_metrics)
    print("=" * 72)

    empty_count = sum(1 for p in pred_aspects if len(p) == 0)
    summary = {
        "tag": args.tag,
        "dataset": args.dataset,
        "task": args.task,
        "split": args.split,
        "low_resource_setting": args.low_resource_setting,
        "original_split": args.original_split,
        "eval_samples": len(eval_texts),
        "retrieval_seconds": retrieval_sec,
        "inference_seconds": inference_sec,
        "total_seconds": round(retrieval_sec + inference_sec, 2),
        "unparsed_predictions": len(false_preds),
        "empty_predictions": empty_count,
        "micro_f1": float(df_metrics.loc["Micro-AVG", "f1"]),
        "macro_f1": float(df_metrics.loc["Macro-AVG", "f1"]),
    }
    print("Summary:", summary)

    out_dir = os.path.join(REPO_ROOT, "outputs", "aspect_contrastive_raft", "evals")
    os.makedirs(out_dir, exist_ok=True)
    split_tag = "orig" if args.original_split else f"split{args.split}_lr{args.low_resource_setting}"
    df_metrics.to_csv(os.path.join(out_dir, f"{args.dataset}_{args.task}_{split_tag}_{args.tag}_metrics.csv"))
    with open(os.path.join(out_dir, f"{args.dataset}_{args.task}_{split_tag}_{args.tag}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
