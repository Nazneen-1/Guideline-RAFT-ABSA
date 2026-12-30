"""Shared retrieval, prompt-formatting, and output-parsing utilities for Approach B RAFT."""

import json
import os
import random
import sys
from types import SimpleNamespace
from typing import List, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from utils.preprocessing import createPrompts, loadDataset


def load_approach_b_dataset(
    data_path: str,
    dataset: str,
    low_resource_setting: int,
    task: str,
    split: int,
    original_split: bool = False,
    seed: int = 42,
):
    """Wrap loadDataset; supports 50-sample fallback on CV splits and subsampling on original_split."""
    if original_split:
        df_train, df_eval, label_space = loadDataset(
            data_path, dataset, 0, task, 0, original_split=True
        )
        if low_resource_setting > 0 and low_resource_setting < len(df_train):
            df_train = df_train.sample(n=low_resource_setting, random_state=seed)
            print(f"[original_split lr={low_resource_setting}] Sampled {len(df_train)} train rows from train.tsv (eval={len(df_eval)}).")
        return df_train, df_eval, label_space

    if low_resource_setting == 50 and split != 0:
        cand = os.path.join(data_path, dataset, f"split_{split}", "train_50.tsv")
        if not os.path.exists(cand):
            df_train, df_eval, label_space = loadDataset(
                data_path, dataset, 500, task, split, original_split=False
            )
            n_sub = min(40, len(df_train))
            df_train = df_train.sample(n=n_sub, random_state=seed)
            print(f"[50-sample fallback] Sampled {len(df_train)} train rows from train_500.tsv (eval={len(df_eval)}).")
            return df_train, df_eval, label_space
    return loadDataset(
        data_path, dataset, low_resource_setting, task, split, original_split=False
    )


class ApproachBRetriever:
    def __init__(
        self,
        retriever_dir: str,
        guideline_path: str,
        error_memory_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = SentenceTransformer(retriever_dir, device=self.device)

        with open(guideline_path, "r", encoding="utf-8") as f:
            self.guidelines = json.load(f)
        self.guideline_texts = [
            f"{g['category']}: {g['definition']} {g['boundary_rules']}"
            for g in self.guidelines
        ]
        self.guideline_emb = self.encoder.encode(
            self.guideline_texts, normalize_embeddings=True, show_progress_bar=False
        )

        self.error_records = []
        self.error_emb = None
        if error_memory_path and os.path.exists(error_memory_path):
            with open(error_memory_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.error_records.append(json.loads(line))
            if self.error_records:
                err_texts = [r["text"] for r in self.error_records]
                self.error_emb = self.encoder.encode(
                    err_texts, normalize_embeddings=True, show_progress_bar=False
                )

    def retrieve_batch(self, texts: List[str], top_k: int = 3, top_err: int = 2) -> List[str]:
        if not texts:
            return []
        q_emb = self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        sim_g = q_emb @ self.guideline_emb.T
        sim_e = (q_emb @ self.error_emb.T) if self.error_emb is not None else None

        blocks = []
        for i, q_text in enumerate(texts):
            lines = []
            top_g_idx = np.argsort(-sim_g[i])[:top_k]
            for idx in top_g_idx:
                g = self.guidelines[idx]
                lines.append(f"- [Rule] {g['category']}: {g['definition']} ({g['boundary_rules']})")

            if sim_e is not None and top_err > 0:
                added = 0
                for idx in np.argsort(-sim_e[i]):
                    rec = self.error_records[idx]
                    if rec["text"].strip() == q_text.strip():
                        continue
                    lines.append(
                        f"- [Boundary Case] \"{rec['text']}\" -> Gold: {rec['gold_tuples']} (avoid {rec['pred_tuples']})"
                    )
                    added += 1
                    if added >= top_err:
                        break
            blocks.append("\n".join(lines))
        return blocks


def inject_retrieved_references(base_prompt: str, retrieved_block: Optional[str]) -> str:
    """Insert ### Retrieved References: before ### Input: while keeping No-RAG identical to createPrompts."""
    if retrieved_block is None:
        return base_prompt
    marker = "\n### Input:\n"
    if marker not in base_prompt:
        raise ValueError("Expected '\\n### Input:\\n' marker in prompt.")
    return base_prompt.replace(
        marker, f"\n### Retrieved References:\n{retrieved_block}\n{marker}", 1
    )


def build_base_prompts(df_train, df_eval, dataset: str, task: str, lang: str, eos_token: str = ""):
    cfg = SimpleNamespace(
        dataset=dataset,
        task=task,
        lang=lang,
        prompt_style="basic",
    )
    return createPrompts(df_train, df_eval, cfg, eos_token=eos_token)


def apply_retrieval_dropout(
    blocks: List[str], dropout_prob: float, rng: random.Random
) -> List[str]:
    if dropout_prob <= 0.0:
        return blocks
    out = []
    for b in blocks:
        if rng.random() < dropout_prob:
            out.append("- [No references retrieved] Rely strictly on the instruction and input text.")
        else:
            out.append(b)
    return out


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
