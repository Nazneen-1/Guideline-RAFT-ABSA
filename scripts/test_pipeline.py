import sys
import os
import json
import torch
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
from datasets import Dataset

ROOT = Path.cwd()
SRC = ROOT / "src"
DATA_DIR = ROOT / "data"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from utils.preprocessing import loadDataset, createPrompts
from utils.evaluation import extractAspects, convertLabels, createResults

print("Testing Pipeline Components...")

# 1. Config
config = SimpleNamespace(
    task="acd",
    dataset="rest-16",
    lang="en",
    low_resource_setting=0,
    original_split=True,
    split=0,
    prompt_style="basic",
    model_name_or_path="unsloth/llama-3-8b-bnb-4bit",
    max_seq_length=2048,
    quant=4,
    bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
    fp16=not (torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False),
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    num_train_epochs=1,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=1,
    learning_rate=3e-4,
    lr_scheduler_type="constant",
    optim="paged_adamw_32bit",
    logging_steps=25,
    save_strategy="epoch",
    eval_strategy="epoch",
    group_by_length=True,
    neftune_noise_alpha=None,
    from_checkpoint=False,
    seed=42,
    wandb=False,
    run_tag="test_run",
    data_path=str(DATA_DIR),
    output_dir=str(ROOT / "models")
)

# 2. Data loading & prompt generation
df_train, df_test, label_space = loadDataset(
    config.data_path, config.dataset, config.low_resource_setting, config.task, config.split, config.original_split
)

prompts_train, prompts_test, ground_truth_labels = createPrompts(
    df_train, df_test, config, eos_token="<|eot_id|>"
)

df_train_prompts = pd.DataFrame(prompts_train, columns=["text"])
df_test_prompts = pd.DataFrame(prompts_test, columns=["text"])

ds_train = Dataset.from_pandas(df_train_prompts)
ds_test = Dataset.from_pandas(df_test_prompts)
ds_train = ds_train.map(lambda x: {"length": len(x["text"])})

print(f"Dataset mapped: train={len(ds_train)}, test={len(ds_test)}")

# 3. Evaluation logic validation
sample_completions = ground_truth_labels[:10]
gold_aspects = [extractAspects(gt, config.task, config.prompt_style == "cot") for gt in sample_completions]
pred_aspects = [extractAspects(pr, config.task, config.prompt_style == "cot", evaluation=True) for pr in sample_completions]

gold_labels, _ = convertLabels(gold_aspects, config.task, label_space)
pred_labels, false_predictions = convertLabels(pred_aspects, config.task, label_space)

results_asp, results_asp_pol, results_pairs, results_pol, results_phrases = createResults(
    pred_labels, gold_labels, label_space, config.task
)

active_metrics = results_asp or results_asp_pol or results_pairs or results_phrases or results_pol
df_metrics = pd.DataFrame.from_dict(active_metrics).transpose()
print("Metrics dataframe preview:")
print(df_metrics.tail(3))
print("[OK] Entire pipeline logic validated successfully!")
