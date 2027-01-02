"""Step 3 of Aspect-Contrastive RAFT: Train QLoRA model with Retrieval-Augmented Instruction Tuning (RAFT).

Uses the exact base hyperparameters from Fehle et al. (2026) Table A.10 / Appendix A.4,
plus Aspect-Contrastive RAFT's ### Retrieved References: block and retrieval dropout.
"""

import argparse
import os
import random
import sys
import time
from datetime import timedelta

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from aspect_contrastive_utils import (
    AspectRetriever,
    apply_retrieval_dropout,
    build_base_prompts,
    inject_retrieved_references,
    load_raft_dataset,
)


def main():
    parser = argparse.ArgumentParser(description="Train Aspect-Contrastive RAFT model.")
    parser.add_argument("--dataset", type=str, default="rest-16", choices=["rest-16", "GERestaurant"])
    parser.add_argument("--task", type=str, default="acsa", choices=["acsa", "tasd"])
    parser.add_argument("--lang", type=str, default="en")
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--low_resource_setting", type=int, default=0)
    parser.add_argument("--original_split", action="store_true")
    parser.add_argument("--base_model", type=str, default="unsloth/llama-3-8b-bnb-4bit")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--top_err", type=int, default=0)
    parser.add_argument("--retrieval_dropout", type=float, default=0.2)
    parser.add_argument("--no_rag", action="store_true", help="Train No-RAG Basic baseline on the same split.")
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--neftune_noise_alpha", type=int, default=5)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    rng = random.Random(args.seed)

    df_train, df_eval, _ = load_raft_dataset(
        os.path.join(REPO_ROOT, "data"),
        args.dataset,
        args.low_resource_setting,
        args.task,
        args.split,
        original_split=args.original_split,
        seed=args.seed,
    )
    train_texts = [str(t) for t in df_train["text"].tolist()]

    if args.no_rag:
        retrieved_blocks = [None] * len(train_texts)
        mode_tag = "no_rag"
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
        retrieved_blocks = retriever.retrieve_batch(train_texts, top_k=args.top_k, top_err=args.top_err)
        retrieved_blocks = apply_retrieval_dropout(retrieved_blocks, args.retrieval_dropout, rng)
        print(f"Retrieved references for {len(train_texts)} train samples in {time.time() - t_ret:.1f}s")
        # Free retriever VRAM before loading LLaMA 3 8B
        del retriever
        torch.cuda.empty_cache()
        mode_tag = f"raft_k{args.top_k}_drop{args.retrieval_dropout}"

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base_prompts_train, _, _ = build_base_prompts(
        df_train, df_eval, args.dataset, args.task, args.lang, eos_token=tokenizer.eos_token
    )
    prompts_train = [
        inject_retrieved_references(p, blk)
        for p, blk in zip(base_prompts_train, retrieved_blocks)
    ]
    ds_train = Dataset.from_pandas(pd.DataFrame({"text": prompts_train}))

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    if args.original_split:
        split_tag = "orig" if args.low_resource_setting == 0 else f"orig_lr{args.low_resource_setting}"
    else:
        split_tag = f"split{args.split}_lr{args.low_resource_setting}"
    seed_suffix = "" if args.seed == 42 else f"_s{args.seed}"
    out_dir = os.path.join(
        REPO_ROOT, "models", "aspect_contrastive_raft", f"{args.dataset}_{args.task}_{split_tag}_{mode_tag}{seed_suffix}"
    )
    os.makedirs(out_dir, exist_ok=True)

    sft_config = SFTConfig(
        output_dir=out_dir,
        dataset_text_field="text",
        max_length=args.max_seq_length,
        packing=False,
        eval_strategy="no",
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant",
        num_train_epochs=args.epochs,
        optim="paged_adamw_32bit",
        bf16=True,
        fp16=False,
        logging_steps=25,
        save_strategy="epoch",
        save_total_limit=2,
        seed=args.seed,
        report_to="none",
        max_grad_norm=0.3,
        neftune_noise_alpha=args.neftune_noise_alpha,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=ds_train,
        eval_dataset=None,
        processing_class=tokenizer,
    )

    t0 = time.time()
    trainer.train()
    elapsed = str(timedelta(seconds=int(time.time() - t0)))
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"\nTraining complete in {elapsed}. Saved adapter -> {out_dir}")


if __name__ == "__main__":
    main()
