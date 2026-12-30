"""
HiCal-ACD: Hierarchical Category Decomposition and Calibrated Multi-Label Decision Boundaries
for Aspect Category Detection (ACD) on SemEval-2016 English Restaurant Dataset (rest-16).
"""

import math
import torch
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional


REST16_CATEGORIES = [
    'AMBIENCE#GENERAL',
    'DRINKS#PRICES',
    'DRINKS#QUALITY',
    'DRINKS#STYLE_OPTIONS',
    'FOOD#PRICES',
    'FOOD#QUALITY',
    'FOOD#STYLE_OPTIONS',
    'LOCATION#GENERAL',
    'RESTAURANT#GENERAL',
    'RESTAURANT#MISCELLANEOUS',
    'RESTAURANT#PRICES',
    'SERVICE#GENERAL'
]

# Hierarchical 2-tier Ontology Mapping: Entity -> Allowed Attributes
ENTITY_ATTRIBUTE_MAP = {
    'AMBIENCE': ['GENERAL'],
    'DRINKS': ['PRICES', 'QUALITY', 'STYLE_OPTIONS'],
    'FOOD': ['PRICES', 'QUALITY', 'STYLE_OPTIONS'],
    'LOCATION': ['GENERAL'],
    'RESTAURANT': ['GENERAL', 'MISCELLANEOUS', 'PRICES'],
    'SERVICE': ['GENERAL']
}

COARSE_ENTITIES = list(ENTITY_ATTRIBUTE_MAP.keys())


class HiCalACD:
    """
    Hierarchical and Calibrated Multi-Label Decision Engine for Aspect Category Detection.
    """
    def __init__(
        self,
        categories: Optional[List[str]] = None,
        base_threshold: float = 0.42,
        temperature: float = 1.0,
        class_weights: Optional[Dict[str, float]] = None
    ):
        self.categories = categories or REST16_CATEGORIES
        self.base_threshold = base_threshold
        self.temperature = temperature
        
        # Default adaptive class thresholds accounting for category rarity/imbalance
        # Rare classes (e.g. DRINKS#STYLE_OPTIONS, RESTAURANT#PRICES) get calibrated lower thresholds
        self.class_thresholds = {
            'AMBIENCE#GENERAL': 0.40,
            'DRINKS#PRICES': 0.38,
            'DRINKS#QUALITY': 0.40,
            'DRINKS#STYLE_OPTIONS': 0.32,
            'FOOD#PRICES': 0.38,
            'FOOD#QUALITY': 0.45,
            'FOOD#STYLE_OPTIONS': 0.34,
            'LOCATION#GENERAL': 0.35,
            'RESTAURANT#GENERAL': 0.42,
            'RESTAURANT#MISCELLANEOUS': 0.38,
            'RESTAURANT#PRICES': 0.35,
            'SERVICE#GENERAL': 0.44
        }
        if class_weights:
            for k, v in class_weights.items():
                if k in self.class_thresholds:
                    self.class_thresholds[k] = v

    @staticmethod
    def compute_sequence_logprob(
        model,
        tokenizer,
        prompt: str,
        target_seq: str,
        device: str = "cuda"
    ) -> float:
        """
        Computes length-normalized log-probability of target_seq given prompt.
        """
        full_text = prompt + target_seq
        prompt_enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        full_enc = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)
        
        prompt_len = prompt_enc["input_ids"].shape[1]
        input_ids = full_enc["input_ids"].to(device)
        labels = input_ids.clone()
        # Mask out prompt tokens so loss is only over target sequence
        labels[:, :prompt_len] = -100
        
        with torch.no_grad():
            outputs = model(input_ids, labels=labels)
            # outputs.loss is negative mean log-likelihood over unmasked tokens
            neg_log_lik = outputs.loss.item()
            
        # Return length-normalized log-probability (higher = more likely)
        return -neg_log_lik

    def score_all_categories(
        self,
        model,
        tokenizer,
        prompt: str,
        device: str = "cuda"
    ) -> Dict[str, float]:
        """
        Scores all 12 candidate categories via length-normalized conditional log-likelihood
        and normalizes with contrastive softmax log-odds.
        """
        raw_scores = {}
        for cat in self.categories:
            cat_seq = f"[{cat}]"
            logp = self.compute_sequence_logprob(model, tokenizer, prompt, cat_seq, device)
            raw_scores[cat] = logp
            
        # Contrastive Softmax Normalization over candidate aspect space
        logp_vals = np.array([raw_scores[cat] for cat in self.categories])
        # Temperature scaling with numerical stability shift
        t = max(self.temperature * 0.8, 0.1)
        scaled_logits = (logp_vals - np.max(logp_vals)) / t
        exp_vals = np.exp(scaled_logits)
        softmax_probs = exp_vals / np.sum(exp_vals)
        
        calibrated_probs = {}
        for cat, prob in zip(self.categories, softmax_probs):
            calibrated_probs[cat] = float(prob)
            
        return calibrated_probs

    def predict(
        self,
        calibrated_probs: Dict[str, float],
        greedy_categories: Optional[List[str]] = None,
        use_hierarchical_pruning: bool = True
    ) -> Tuple[List[str], Dict[str, any]]:
        """
        Applies dual-margin consensus gating:
        1. Verifies greedy candidates against calibrated log-odds (filters hallucinations).
        2. Recovers high-confidence missed categories (fixes false negatives on rare classes).
        """
        greedy_categories = greedy_categories or []
        selected_categories = set()
        diagnostics = {
            "entity_activations": {},
            "accepted": [],
            "pruned_hallucinations": [],
            "recovered_false_negatives": [],
            "calibrated_probabilities": calibrated_probs
        }
        
        # Step 1: Detect coarse entity activations
        entity_scores = {entity: 0.0 for entity in COARSE_ENTITIES}
        for cat, prob in calibrated_probs.items():
            entity = cat.split('#')[0]
            if prob > entity_scores[entity]:
                entity_scores[entity] = prob
        diagnostics["entity_activations"] = entity_scores

        # Step 2: Verify Greedy Generations (High Precision Filter)
        for cat in greedy_categories:
            if cat in calibrated_probs:
                prob = calibrated_probs[cat]
                # If greedy predicted it and probability is above verification margin (0.05)
                if prob >= 0.05:
                    selected_categories.add(cat)
                    diagnostics["accepted"].append(cat)
                else:
                    diagnostics["pruned_hallucinations"].append(cat)

        # Step 3: High-Confidence Recovery of Missed Minority Classes
        for cat, prob in calibrated_probs.items():
            thresh = self.class_thresholds.get(cat, self.base_threshold)
            entity = cat.split('#')[0]
            # If contrastive confidence is high (>0.30 or per-class threshold) and supported by entity
            recovery_threshold = max(thresh * 0.75, 0.28)
            if prob >= recovery_threshold and entity_scores[entity] >= 0.25:
                if cat not in selected_categories:
                    selected_categories.add(cat)
                    diagnostics["recovered_false_negatives"].append(cat)

        # Step 4: Fallback if greedy was empty and no category met threshold
        if not selected_categories and calibrated_probs:
            top_cat, top_prob = max(calibrated_probs.items(), key=lambda x: x[1])
            if top_prob >= 0.20:
                selected_categories.add(top_cat)
                diagnostics["accepted"].append(top_cat)

        final_list = sorted(list(selected_categories))
        return final_list, diagnostics


def evaluate_hical_predictions(
    predictions: List[List[str]],
    ground_truths: List[List[str]],
    categories: Optional[List[str]] = None
) -> Dict[str, any]:
    """
    Evaluates micro and macro Precision, Recall, and F1 across all 12 categories.
    """
    categories = categories or REST16_CATEGORIES
    
    tp_total, fp_total, fn_total = 0, 0, 0
    per_class = {}
    
    for cat in categories:
        tp, fp, fn = 0, 0, 0
        for pred, gold in zip(predictions, ground_truths):
            in_pred = cat in pred
            in_gold = cat in gold
            if in_pred and in_gold:
                tp += 1
            elif in_pred and not in_gold:
                fp += 1
            elif not in_pred and in_gold:
                fn += 1
                
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        
        per_class[cat] = {
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1": round(f1 * 100, 2),
            "support": tp + fn
        }
        tp_total += tp
        fp_total += fp
        fn_total += fn
        
    micro_prec = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    micro_rec = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    micro_f1 = 2 * micro_prec * micro_rec / (micro_prec + micro_rec) if (micro_prec + micro_rec) > 0 else 0.0
    
    macro_prec = np.mean([v["precision"] for v in per_class.values()])
    macro_rec = np.mean([v["recall"] for v in per_class.values()])
    macro_f1 = np.mean([v["f1"] for v in per_class.values()])
    
    results = per_class
    results["Micro-AVG"] = {
        "precision": round(micro_prec * 100, 2),
        "recall": round(micro_rec * 100, 2),
        "f1": round(micro_f1 * 100, 2),
        "support": tp_total + fn_total
    }
    results["Macro-AVG"] = {
        "precision": round(macro_prec, 2),
        "recall": round(macro_rec, 2),
        "f1": round(macro_f1, 2),
        "support": tp_total + fn_total
    }
    return results
