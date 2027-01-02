"""Build the Aspect-Contrastive RAFT two-part knowledge memory:
1. Atomic aspect-category guideline & boundary-disambiguation rules.
2. Validation-split error-correction memory from the base LLaMA-FT-ABSA model.

Strictly leak-free: never reads test.tsv (or split_k/test_full.tsv when split != 0).
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from types import SimpleNamespace

import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from utils.evaluation import convertLabels, createResults, extractAspects
from utils.preprocessing import createPrompts, loadDataset


REST16_ATOMIC_GUIDELINES = [
    {
        "category": "AMBIENCE#GENERAL",
        "definition": "Atmosphere inside and outside the restaurant, decor, seating, facilities, and general noise level.",
        "boundary_rules": "Use AMBIENCE#GENERAL (not RESTAURANT#MISCELLANEOUS) for physical environment, lighting, music, cleanliness, or crowding. Use LOCATION#GENERAL for neighborhood/view/parking.",
    },
    {
        "category": "DRINKS#PRICES",
        "definition": "General pricing level or value-for-money specifically of drinks (wine, cocktails, beer, coffee).",
        "boundary_rules": "Use DRINKS#PRICES (not FOOD#PRICES or RESTAURANT#PRICES) whenever price comments explicitly target beverages.",
    },
    {
        "category": "DRINKS#QUALITY",
        "definition": "Taste, freshness, preparation, or quality of drinks.",
        "boundary_rules": "Use DRINKS#QUALITY (not DRINKS#STYLE_OPTIONS) for how good/bad a drink tastes; use DRINKS#STYLE_OPTIONS for drink menu variety or portion size.",
    },
    {
        "category": "DRINKS#STYLE_OPTIONS",
        "definition": "Selection, variety, availability, or portion/serving style of drinks and the drinks menu.",
        "boundary_rules": "Use DRINKS#STYLE_OPTIONS (not DRINKS#QUALITY) for drink list breadth, pairing options, or pour size.",
    },
    {
        "category": "FOOD#PRICES",
        "definition": "General pricing level or value-for-money specifically of food dishes.",
        "boundary_rules": "Use FOOD#PRICES (not RESTAURANT#PRICES) when price comments refer to specific dishes or food items rather than the overall bill.",
    },
    {
        "category": "FOOD#QUALITY",
        "definition": "Taste, freshness, seasoning, temperature, and cooking quality of food dishes.",
        "boundary_rules": "Use FOOD#QUALITY (not FOOD#STYLE_OPTIONS) for flavor, freshness, or preparation; use FOOD#STYLE_OPTIONS for portion size, presentation, or menu variety.",
    },
    {
        "category": "FOOD#STYLE_OPTIONS",
        "definition": "Selection of food, menu variety, vegetarian/dietary options, portion size, and plating/presentation.",
        "boundary_rules": "Use FOOD#STYLE_OPTIONS (not FOOD#QUALITY) for menu choices, dish variety, or portion size.",
    },
    {
        "category": "LOCATION#GENERAL",
        "definition": "Location of the restaurant, neighborhood convenience, street accessibility, or scenic view.",
        "boundary_rules": "Use LOCATION#GENERAL (not AMBIENCE#GENERAL) for where the restaurant is situated, transit access, or external view.",
    },
    {
        "category": "SERVICE#GENERAL",
        "definition": "Service quality in general, attitude/friendliness of staff, waiting times, reservations, or takeaway/delivery.",
        "boundary_rules": "Use SERVICE#GENERAL for waiters, hosts, bartenders, speed of service, and attentiveness.",
    },
    {
        "category": "RESTAURANT#GENERAL",
        "definition": "Overall/general opinions about the restaurant as a whole without targeting a specific sub-aspect.",
        "boundary_rules": "Use RESTAURANT#GENERAL (not RESTAURANT#MISCELLANEOUS) for holistic praise/criticism ('great place', 'will return', 'disappointing spot').",
    },
    {
        "category": "RESTAURANT#PRICES",
        "definition": "General pricing level or overall value of a restaurant visit (the total bill).",
        "boundary_rules": "Use RESTAURANT#PRICES (not FOOD#PRICES or DRINKS#PRICES) when price refers to the whole restaurant or overall bill without naming food/drinks.",
    },
    {
        "category": "RESTAURANT#MISCELLANEOUS",
        "definition": "Miscellaneous opinions about the restaurant not covered by food, drinks, service, ambience, location, or prices (e.g., popularity, reputation, crowd type, specials, policies).",
        "boundary_rules": "Use RESTAURANT#MISCELLANEOUS (not RESTAURANT#GENERAL or AMBIENCE#GENERAL) for specific non-ambience restaurant traits like reservations policy, clientele, or hype.",
    },
]

GERESTAURANT_ATOMIC_GUIDELINES = [
    {
        "category": "FOOD",
        "definition": "Food and drinks in general, specific dishes, taste, quality, and portions.",
        "boundary_rules": "Use FOOD (not PRICE) for taste/quality/selection of dishes or drinks.",
    },
    {
        "category": "SERVICE",
        "definition": "Ratings on service in general, staff attitude, waiting times, and takeaway.",
        "boundary_rules": "Use SERVICE for staff friendliness, attentiveness, and speed.",
    },
    {
        "category": "PRICE",
        "definition": "General pricing level or prices of food, drinks, or restaurant services.",
        "boundary_rules": "Use PRICE whenever cost, expensiveness, or value-for-money is mentioned.",
    },
    {
        "category": "AMBIENCE",
        "definition": "Atmosphere inside and outside the restaurant, facilities, and general noise level.",
        "boundary_rules": "Use AMBIENCE (not GENERAL-IMPRESSION) for decor, seating, or atmosphere.",
    },
    {
        "category": "GENERAL-IMPRESSION",
        "definition": "Opinions on the restaurant as a whole without focus on a specific aspect category.",
        "boundary_rules": "Use GENERAL-IMPRESSION for overall recommendations or holistic impressions.",
    },
]


def clean_first_list_boundary(text: str) -> str:
    text = (
        text.split("\n\n")[0]
        .split("### Input:")[0]
        .split("###")[0]
        .split("Sentence:")[0]
        .strip()
    )
    if "[" in text:
        l_idx = text.find("[")
        r_idx = text.find("]", l_idx)
        if r_idx != -1:
            return text[l_idx : r_idx + 1].strip()
    return text.strip()


def run_batched_inference(prompts, adapter_dir, base_model_name, batch_size=16, max_new_tokens=96):
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    eos_ids = [tokenizer.eos_token_id]
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id not in eos_ids:
        eos_ids.append(eot_id)

    preds_raw = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="Validation Inference"):
        batch = prompts[i : i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to("cuda")
        input_width = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=max_new_tokens,
                use_cache=True,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
            )
        for tok_seq in out:
            gen_toks = tok_seq[input_width:]
            completion = tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
            preds_raw.append(clean_first_list_boundary(completion))
    return preds_raw


def classify_error_row(gold_pairs, pred_pairs):
    gold_set = set(tuple(x) for x in gold_pairs)
    pred_set = set(tuple(x) for x in pred_pairs)
    if gold_set == pred_set:
        return None

    missed = sorted(gold_set - pred_set)
    extra = sorted(pred_set - gold_set)

    gold_cats = {c: p for c, p in gold_set}
    pred_cats = {c: p for c, p in pred_set}
    polarity_flips = [
        (c, pred_cats[c], gold_cats[c])
        for c in (set(gold_cats) & set(pred_cats))
        if gold_cats[c] != pred_cats[c]
    ]

    error_types = []
    if polarity_flips:
        error_types.append("polarity_flip")
    if any(c not in pred_cats for c, _ in missed):
        error_types.append("omission_fn")
    if any(c not in gold_cats for c, _ in extra):
        error_types.append("boundary_or_hallucination_fp")

    involved = sorted({c for c, _ in gold_set} | {c for c, _ in pred_set})
    return {
        "gold_tuples": [list(x) for x in sorted(gold_set)],
        "pred_tuples": [list(x) for x in sorted(pred_set)],
        "missed_tuples": [list(x) for x in missed],
        "false_positive_tuples": [list(x) for x in extra],
        "polarity_flips": [list(x) for x in polarity_flips],
        "error_types": error_types,
        "involved_categories": involved,
    }


def main():
    parser = argparse.ArgumentParser(description="Build Aspect-Contrastive RAFT guideline & validation error memory.")
    parser.add_argument("--dataset", type=str, default="rest-16", choices=["rest-16", "GERestaurant"])
    parser.add_argument("--task", type=str, default="acsa", choices=["acsa", "tasd"])
    parser.add_argument("--lang", type=str, default="en")
    parser.add_argument("--split", type=int, default=0, help="Use 0 for HT val_full.tsv; if >0, carves 15% val from train_split only (never touches test).")
    parser.add_argument("--low_resource_setting", type=int, default=0)
    parser.add_argument("--prompt_style", type=str, default="basic")
    parser.add_argument(
        "--adapter_dir",
        type=str,
        default=os.path.join(REPO_ROOT, "models", "fehle_reproduction_acsa_basic", "EN-Rest_ACSA_Basic_FULL_Fehle2026"),
    )
    parser.add_argument("--base_model", type=str, default="unsloth/llama-3-8b-bnb-4bit")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--guidelines_only", action="store_true", help="Only write the atomic guideline JSON and exit.")
    parser.add_argument("--out_dir", type=str, default=os.path.join(REPO_ROOT, "outputs", "aspect_contrastive_raft"))
    args = parser.parse_args()

    set_seed(42)
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Save Atomic Guideline & Boundary Rules Store
    guidelines = REST16_ATOMIC_GUIDELINES if args.dataset == "rest-16" else GERESTAURANT_ATOMIC_GUIDELINES
    guideline_path = os.path.join(args.out_dir, f"guideline_memory_{args.dataset}_{args.task}.json")
    with open(guideline_path, "w", encoding="utf-8") as f:
        json.dump(guidelines, f, indent=2, ensure_ascii=False)
    print(f"[1/2] Saved {len(guidelines)} atomic guideline entries -> {guideline_path}")
    if args.guidelines_only:
        return

    # 2. Load validation split strictly without touching test.tsv
    data_path = os.path.join(REPO_ROOT, "data")
    df_train, df_val, label_space = loadDataset(
        data_path, args.dataset, args.low_resource_setting, args.task, args.split, original_split=False
    )
    if args.split != 0:
        # Guard: when split != 0, loadDataset returns split_k/test_full.tsv as df_val.
        # Never leak split_k/test_full.tsv into error memory; hold out 15% of df_train instead.
        n_val = max(1, int(0.15 * len(df_train)))
        df_val = df_train.sample(n=n_val, random_state=42)
        df_train = df_train.drop(df_val.index)
        print(f"[GUARD] Carved {len(df_val)} validation rows from train split_{args.split} (test_full.tsv untouched).")

    cfg = SimpleNamespace(
        task=args.task,
        dataset=args.dataset,
        lang=args.lang,
        low_resource_setting=args.low_resource_setting,
        original_split=False,
        split=args.split,
        prompt_style=args.prompt_style,
    )
    _, prompts_val, gt_val = createPrompts(df_train, df_val, cfg, eos_token="<|eot_id|>")

    t0 = time.time()
    preds_raw = run_batched_inference(
        prompts_val, args.adapter_dir, args.base_model, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens
    )
    print(f"Validation inference finished in {time.time() - t0:.1f}s on {len(prompts_val)} samples.")

    gold_aspects = [extractAspects(gt, args.task, False) for gt in gt_val]
    pred_aspects = [extractAspects(pr, args.task, False, evaluation=True) for pr in preds_raw]

    gold_labels, _ = convertLabels(gold_aspects, args.task, label_space)
    pred_labels, false_preds = convertLabels(pred_aspects, args.task, label_space)
    _, results_asp_pol, _, _, _ = createResults(pred_labels, gold_labels, label_space, args.task)
    df_metrics = pd.DataFrame.from_dict(results_asp_pol).transpose()
    print("\nValidation Split Metrics (Base Model):")
    print(df_metrics.loc[["Micro-AVG", "Macro-AVG"]])

    # Build error-correction records
    error_records = []
    err_counter = Counter()
    for idx, (sample_id, row) in enumerate(df_val.iterrows()):
        info = classify_error_row(gold_aspects[idx], pred_aspects[idx])
        if info is None:
            continue
        for et in info["error_types"]:
            err_counter[et] += 1
        cue = f"Predicted {info['pred_tuples']} -> Gold {info['gold_tuples']}"
        error_records.append(
            {
                "id": str(sample_id),
                "text": str(row["text"]),
                **info,
                "correction_cue": cue,
            }
        )

    mem_path = os.path.join(
        args.out_dir, f"error_memory_{args.dataset}_{args.task}_split{args.split}_lr{args.low_resource_setting}.jsonl"
    )
    with open(mem_path, "w", encoding="utf-8") as f:
        for rec in error_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n[2/2] Saved {len(error_records)} / {len(df_val)} validation error records -> {mem_path}")
    print("Error type counts:", dict(err_counter))
    print(f"Unparsed predictions: {len(false_preds)}")


if __name__ == "__main__":
    main()
