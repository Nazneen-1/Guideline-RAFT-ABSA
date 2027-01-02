# Guideline-RAFT-ABSA

## Overview

This repository contains code for fine-tuning Llama 3 8B on English and German restaurant reviews. It extends [Fehle et al.’s ABSA implementation](https://github.com/JakobFehle/Fine-Tuning-LLMs-for-ABSA) to test whether retrieving annotation guidelines helps the model identify which aspects of a restaurant a customer liked or disliked.

The task is **Aspect Category Sentiment Analysis (ACSA)**. For example, given the review

> The pasta was delicious, but the waiter was rude.

the expected output is

```text
[(FOOD#QUALITY, POSITIVE), (SERVICE#GENERAL, NEGATIVE)]
```

## Key Findings

- On Rest-16 with 40 training sentences per fold, retrieval improved mean micro-F1 from **66.63 to 68.48** and macro-F1 from **49.59 to 54.84** across three seeds and five folds.
- The gains varied by dataset and training size. With 40 sentences per fold on GERestaurant, micro-F1 fell by 2.20 points in the single-seed comparison.

See the [paired scores](results/aspect_contrastive_raft/cross_validation/cv_folds_rest-16_acsa_lr50_s3.csv) and [all saved results](results/). The three seeds reuse the same five test folds, so the pooled statistical tests are exploratory.

## Method

Both models use QLoRA to fine-tune Llama 3 8B. The baseline receives an instruction and a review. The retrieval-augmented model (RAFT) also receives the three most relevant category guidelines, selected by a retriever trained on sentence–category pairs. During training, the script drops the retrieved guidelines from 20% of prompts on average.

## Datasets

- [Rest-16](https://alt.qcri.org/semeval2016/task5/) — English restaurant reviews, 12 aspect categories.
- [GERestaurant](https://aclanthology.org/2024.konvens-main.14/) — German restaurant reviews, 5 aspect categories.

Run `python scripts/prepare_data.py --download` to fetch and verify the 76 processed files. See [data setup and sources](data/) for dataset terms and offline setup. Model weights are separate.

## Repository Structure

- [Base_Reproduction.ipynb](Base_Reproduction.ipynb) — reproduces the English ACSA baseline from the original study.
- [src/utils/](src/utils/) — prompt templates, preprocessing and evaluation.
- [scripts/](scripts/) — data preparation, retrieval, training and evaluation.
- [analysis/](analysis/) — scripts for checking saved runs and predictions.
- [Cross-validation](results/aspect_contrastive_raft/cross_validation/) — cross-validation scores by fold and aggregate statistics.
- [results/](results/) — guideline banks, individual evaluations and retriever benchmarks.

## Running the Code

### Check the saved results

With Python 3.10, you can check the three-seed results without a GPU, datasets or additional packages.

```sh
git clone https://github.com/Nazneen-1/Guideline-RAFT-ABSA.git
cd Guideline-RAFT-ABSA
python analysis/audit_three_seeds.py
```

To recalculate all eight cross-validation summaries, run

```sh
python -m pip install numpy==2.2.6 pandas==2.3.3 scipy==1.15.3
python scripts/replay_metrics.py
```

### Prepare the data

Use a Python 3.10 virtual environment with CUDA-enabled PyTorch. Follow the [setup instructions](REPRODUCING.md#2-set-up-training) for GPU requirements and model access. From the repository root, install the dependencies, download the datasets and check the splits.

```sh
python -m pip install -r requirements.txt
python scripts/prepare_data.py --download
python scripts/check_splits.py
python scripts/test_pipeline.py
```

### Train and evaluate

Build the English guideline bank and run the baseline and RAFT on the first Rest-16 fold.

```sh
python scripts/build_guideline_memory.py --dataset rest-16 --task acsa --lang en --guidelines_only
python scripts/run_raft_cv.py --dataset rest-16 --task acsa --lang en --low_resource_setting 50 --splits 1
```

To reproduce the three-seed comparison across all five folds, use the same guideline bank and run

```sh
python scripts/run_raft_cv.py --dataset rest-16 --task acsa --lang en --low_resource_setting 50 --seeds 42 100 202
```

The `50` setting uses 40 training sentences per CV fold and 50 for the official test run. The runner reuses completed folds. New scores go to `outputs/aspect_contrastive_raft/`.

For GERestaurant, the experiments use German reviews with English instructions. Run all five folds with seed 42 as follows.

```sh
python scripts/build_guideline_memory.py --dataset GERestaurant --task acsa --lang en --guidelines_only
python scripts/run_raft_cv.py --dataset GERestaurant --task acsa --lang en --low_resource_setting 50 --seeds 42
```

### Run experiment suites

Preview the training and evaluation steps for each suite without starting a GPU run.

```sh
python scripts/reproduce.py cv
python scripts/reproduce.py official
python scripts/reproduce.py ablations
```

Append `--execute` to the suite you want to run, for example `python scripts/reproduce.py cv --execute`. Use a separate checkout for ablations and prepare the baseline adapter first. See [REPRODUCING.md](REPRODUCING.md) for the baseline notebook and full experiment setup.

## Attribution and license

Modified on 2026-12-30 for this independent distribution. Based on [Fehle et al.’s implementation](https://github.com/JakobFehle/Fine-Tuning-LLMs-for-ABSA/tree/ccb7736e971c5999a09489de79cdbe1d1b265068). The original authors retain rights to their work. This distribution retains upstream utilities and prompt templates, changes ACD bracket validation in evaluation.py and removes the end-of-sequence token from test prompts in preprocessing.py. It adds guideline retrieval, adapter training and evaluation, paired fold comparisons and error analysis. The upstream baseline suites are omitted. On 2027-01-02 this distribution reorganized the RAFT scripts and published results, updated verification and separated new runs from archived scores.

Distributed under the [GNU General Public License version 3](LICENSE), without warranty. No datasets or model weights are bundled.

## Citation

Please cite the base study when using this work.

Jakob Fehle, Udo Kruschwitz, Nils Constantin Hellwig and Christian Wolff (2026). *Leveraging fine-tuning of large language models for aspect-based sentiment analysis in resource-scarce environments*. Knowledge-Based Systems 336, 115277.
