"""Step 2 of Aspect-Contrastive RAFT: Benchmark & train the Aspect-Aware Guideline Retriever.

Compares Recall@k (k=1,3,5) of matching ground-truth aspect categories between:
1. TF-IDF lexical baseline
2. Zero-shot dense retriever (e.g., BAAI/bge-base-en-v1.5)
3. Aspect-Contrastive fine-tuned retriever (trained on train split aspect-category pairs)
"""

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from sentence_transformers import InputExample, SentenceTransformer
from sentence_transformers.losses import CosineSimilarityLoss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import DataLoader

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from aspect_contrastive_utils import load_raft_dataset


def get_gold_categories(row, task="acsa"):
    # row['labels'] is a list of strings like ['(SERVICE#GENERAL, NEGATIVE)']
    cats = set()
    for item in row["labels"]:
        if isinstance(item, str):
            s = item.strip().lstrip("(").rstrip(")")
            parts = [p.strip().strip("'\"") for p in s.split(",")]
            if task == "tasd" and len(parts) >= 2:
                cats.add(parts[1])
            elif len(parts) >= 1 and parts[0]:
                cats.add(parts[0])
        elif isinstance(item, (list, tuple)) and len(item) >= 1:
            cats.add(str(item[0]).strip())
    return sorted(cats)


def evaluate_retrieval(sim_matrix, eval_gold_cats, guideline_cats, ks=(1, 3, 5)):
    """sim_matrix: shape [num_eval, num_guidelines]"""
    metrics = {}
    per_cat_hits = {k: defaultdict(int) for k in ks}
    per_cat_total = defaultdict(int)

    for cats in eval_gold_cats:
        for c in cats:
            per_cat_total[c] += 1

    for k in ks:
        total_gold = 0
        total_hits = 0
        all_covered = 0
        for i, gold_cats in enumerate(eval_gold_cats):
            top_idx = np.argsort(-sim_matrix[i])[:k]
            retrieved = {guideline_cats[j] for j in top_idx}
            hits = sum(1 for c in gold_cats if c in retrieved)
            total_hits += hits
            total_gold += len(gold_cats)
            if len(gold_cats) > 0 and hits == len(gold_cats):
                all_covered += 1
            for c in gold_cats:
                if c in retrieved:
                    per_cat_hits[k][c] += 1

        metrics[f"Recall@{k}"] = round(total_hits / max(1, total_gold), 4)
        metrics[f"FullCoverage@{k}"] = round(all_covered / max(1, len(eval_gold_cats)), 4)

    rare_cats = ["DRINKS#PRICES", "RESTAURANT#MISCELLANEOUS", "FOOD#STYLE_OPTIONS", "LOCATION#GENERAL"]
    metrics["RareCategory_Recall@3"] = {
        c: round(per_cat_hits[3][c] / max(1, per_cat_total[c]), 4)
        for c in rare_cats
        if per_cat_total[c] > 0
    }
    return metrics


def build_contrastive_pairs(
    df_train, guidelines, task="acsa", negatives_per_pos=2, class_balanced=True, max_per_cat=150, seed=42
):
    rng = random.Random(seed)
    cat_to_text = {
        g["category"]: f"{g['category']}: {g['definition']} {g['boundary_rules']}"
        for g in guidelines
    }
    all_cats = list(cat_to_text.keys())

    pos_by_cat = defaultdict(list)
    for _, row in df_train.iterrows():
        sent = str(row["text"])
        pos_cats = get_gold_categories(row, task=task)
        neg_pool = [c for c in all_cats if c not in pos_cats]
        for pc in pos_cats:
            if pc in cat_to_text:
                pos_by_cat[pc].append((sent, neg_pool))

    examples = []
    if not class_balanced:
        for pc, items in pos_by_cat.items():
            for sent, neg_pool in items:
                examples.append(InputExample(texts=[sent, cat_to_text[pc]], label=1.0))
                if neg_pool:
                    for nc in rng.sample(neg_pool, k=min(negatives_per_pos, len(neg_pool))):
                        examples.append(InputExample(texts=[sent, cat_to_text[nc]], label=0.0))
        return examples

    max_count = max((len(v) for v in pos_by_cat.values()), default=1)
    target_count = max(10, min(max_count, max_per_cat))

    for cat in all_cats:
        items = pos_by_cat.get(cat, [])
        if not items:
            # Self-anchor rare/unseen category definition when 0 training examples exist
            g = next(x for x in guidelines if x["category"] == cat)
            anchor_text = f"{g['definition']} {g['boundary_rules']}"
            neg_pool = [c for c in all_cats if c != cat]
            for _ in range(target_count):
                examples.append(InputExample(texts=[anchor_text, cat_to_text[cat]], label=1.0))
                for nc in rng.sample(neg_pool, k=min(negatives_per_pos, len(neg_pool))):
                    examples.append(InputExample(texts=[anchor_text, cat_to_text[nc]], label=0.0))
            continue

        if len(items) < target_count:
            sampled = [items[i % len(items)] for i in range(target_count)]
            # Shuffle slightly by sampling with replacement after covering all items once
            extra = rng.choices(items, k=target_count - len(items))
            sampled = items + extra
        elif len(items) > target_count:
            sampled = rng.sample(items, k=target_count)
        else:
            sampled = items

        for sent, neg_pool in sampled:
            examples.append(InputExample(texts=[sent, cat_to_text[cat]], label=1.0))
            if neg_pool:
                for nc in rng.sample(neg_pool, k=min(negatives_per_pos, len(neg_pool))):
                    examples.append(InputExample(texts=[sent, cat_to_text[nc]], label=0.0))

    rng.shuffle(examples)
    return examples


def main():
    parser = argparse.ArgumentParser(description="Benchmark and train Aspect-Contrastive RAFT retriever.")
    parser.add_argument("--dataset", type=str, default="rest-16", choices=["rest-16", "GERestaurant"])
    parser.add_argument("--task", type=str, default="acsa")
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--low_resource_setting", type=int, default=0)
    parser.add_argument("--original_split", action="store_true", help="Use official train.tsv / test.tsv split.")
    parser.add_argument("--model_name", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--train_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class_balanced", action="store_true", help="Enable class-balanced oversampling (opt-in ablation).")
    parser.add_argument("--out_dir", type=str, default=os.path.join(REPO_ROOT, "outputs", "aspect_contrastive_raft"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    guideline_path = os.path.join(args.out_dir, f"guideline_memory_{args.dataset}_{args.task}.json")
    if not os.path.isfile(guideline_path):
        guideline_path = os.path.join(REPO_ROOT, "results", "aspect_contrastive_raft", "guidelines", os.path.basename(guideline_path))
    if not os.path.exists(guideline_path):
        raise FileNotFoundError(
            f"Missing {guideline_path}. Run scripts/build_guideline_memory.py first."
        )
    with open(guideline_path, "r", encoding="utf-8") as f:
        guidelines = json.load(f)

    guideline_cats = [g["category"] for g in guidelines]
    guideline_texts = [f"{g['category']}: {g['definition']} {g['boundary_rules']}" for g in guidelines]

    df_train, df_eval, _ = load_raft_dataset(
        os.path.join(REPO_ROOT, "data"),
        args.dataset,
        args.low_resource_setting,
        args.task,
        args.split,
        original_split=args.original_split,
        seed=args.seed,
    )
    eval_texts = [str(t) for t in df_eval["text"].tolist()]
    eval_gold_cats = [get_gold_categories(row, task=args.task) for _, row in df_eval.iterrows()]

    results = {}

    # 1. TF-IDF Baseline
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    tfidf_docs = vec.fit_transform(guideline_texts + eval_texts)
    sim_tfidf = cosine_similarity(tfidf_docs[len(guideline_texts):], tfidf_docs[:len(guideline_texts)])
    results["tfidf_baseline"] = evaluate_retrieval(sim_tfidf, eval_gold_cats, guideline_cats)
    print("\n[1/3] TF-IDF Baseline:", results["tfidf_baseline"])

    # 2. Zero-shot Dense Retriever
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dense = SentenceTransformer(args.model_name, device=device)
    g_emb = dense.encode(guideline_texts, normalize_embeddings=True, show_progress_bar=False)
    e_emb = dense.encode(eval_texts, normalize_embeddings=True, show_progress_bar=False)
    sim_zeroshot = e_emb @ g_emb.T
    results["zeroshot_dense"] = evaluate_retrieval(sim_zeroshot, eval_gold_cats, guideline_cats)
    print(f"\n[2/3] Zero-Shot Dense ({args.model_name}):", results["zeroshot_dense"])

    # 3. Aspect-Contrastive Fine-Tuned Retriever
    train_examples = build_contrastive_pairs(
        df_train,
        guidelines,
        task=args.task,
        negatives_per_pos=2,
        class_balanced=args.class_balanced,
        seed=args.seed,
    )
    train_loader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
    train_loss = CosineSimilarityLoss(model=dense)

    t0 = time.time()
    dense.fit(
        train_objectives=[(train_loader, train_loss)],
        epochs=args.train_epochs,
        warmup_steps=max(10, int(0.1 * len(train_loader) * args.train_epochs)),
        show_progress_bar=True,
    )
    ft_time = round(time.time() - t0, 1)

    g_emb_ft = dense.encode(guideline_texts, normalize_embeddings=True, show_progress_bar=False)
    e_emb_ft = dense.encode(eval_texts, normalize_embeddings=True, show_progress_bar=False)
    sim_ft = e_emb_ft @ g_emb_ft.T
    results["aspect_contrastive_ft"] = evaluate_retrieval(sim_ft, eval_gold_cats, guideline_cats)
    results["aspect_contrastive_ft"]["train_seconds"] = ft_time
    print(f"\n[3/3] Aspect-Contrastive Fine-Tuned ({ft_time}s):", results["aspect_contrastive_ft"])

    split_tag = "orig" if args.original_split else f"split{args.split}"
    seed_suffix = "" if args.seed == 42 else f"_s{args.seed}"
    save_model_dir = os.path.join(args.out_dir, f"retriever_{args.dataset}_{split_tag}_lr{args.low_resource_setting}{seed_suffix}")
    dense.save(save_model_dir)
    bench_path = os.path.join(args.out_dir, f"retriever_benchmark_{args.dataset}_{split_tag}_lr{args.low_resource_setting}{seed_suffix}.json")
    with open(bench_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved fine-tuned retriever -> {save_model_dir}")
    print(f"Saved benchmark report   -> {bench_path}")


if __name__ == "__main__":
    main()
