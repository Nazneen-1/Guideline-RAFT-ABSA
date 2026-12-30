# Guideline RAFT for restaurant sentiment analysis

Does retrieving annotation guidelines help a language model identify what a diner liked or disliked? This project compares a fine-tuned Llama 3 8B baseline with retrieval-augmented fine-tuning (RAFT) on English and German restaurant reviews.

The main task is aspect category sentiment analysis (ACSA). For example, “The pasta was delicious but the waiter was rude” has two labels, FOOD#QUALITY (positive) and SERVICE#GENERAL (negative).

See the [reproduction guide](REPRODUCING.md) for offline score verification, the baseline notebook, official tests, ablations and known limitations.

## Three-seed results on Rest-16

The low-resource comparison uses 40 training reviews per fold, sampled from the same five training partitions with seeds 42, 100 and 202. Each pair evaluates the baseline and RAFT on the same held-out reviews. Scores are on a 0–100 scale.

| Seed | Baseline micro-F1 | RAFT micro-F1 | Change | Baseline macro-F1 | RAFT macro-F1 | Change |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 66.92 | 68.11 | +1.19 | 47.61 | 53.48 | +5.87 |
| 100 | 66.55 | 68.53 | +1.98 | 54.86 | 55.66 | +0.80 |
| 202 | 66.42 | 68.80 | +2.38 | 46.29 | 55.38 | +9.08 |
| **Mean** | **66.63** | **68.48** | **+1.85** | **49.59** | **54.84** | **+5.25** |

RAFT improved micro-F1 in 9 of 15 pairs and macro-F1 in 11. Averaging across seeds within each fold gives gains in three of five folds for micro-F1 and four for macro-F1. The pooled tests reuse held-out reviews, so their p-values are exploratory. Changes are calculated before rounding.

[Download the paired scores](metrics/cv_folds_rest-16_acsa_lr50_s3.csv) or run `python analysis/audit_three_seeds.py` with Python 3.10 and no additional packages. See the [aggregate statistics](metrics/cv_summary_rest-16_acsa_lr50_s3.json) and [reproduction guide](REPRODUCING.md).

## Single-seed comparisons

Mean micro-F1 across five folds, on a 0–100 scale. The nominal 50 setting uses 40 training examples per fold (seed 42). Official 50-example tests use 50.

| Dataset | Training rows per fold | Baseline | RAFT | Difference | Wilcoxon p |
|---|---:|---:|---:|---:|---:|
| Rest-16 | 40 | 66.92 | 68.11 | +1.19 | 0.44 |
| GERestaurant | 40 | 74.03 | 71.83 | −2.20 | 0.06 |
| Rest-16 | Full | 82.16 | 80.95 | −1.21 | 0.1875 |

Retrieval helped on average in the English 40-row CV run. None of these paired comparisons reached p < 0.05. See [saved fold scores](metrics/) for variation across folds and additional experiments.

## Run the comparison

Use Python 3.10 and an NVIDIA GPU suitable for 4-bit fine-tuning. Install CUDA-enabled PyTorch first (the research environment used 2.11.0+cu128). The package pins reflect the local environment. A clean install has yet to be verified.

1. From the repository root, run `python -m pip install -r requirements.txt`.
2. Obtain authorized copies of the [upstream processed splits](https://github.com/JakobFehle/Fine-Tuning-LLMs-for-ABSA/tree/ccb7736e971c5999a09489de79cdbe1d1b265068/data). Preserve data/rest-16/ and data/GERestaurant/ including split_1 through split_5 and the TSV files. Check the [SemEval](https://alt.qcri.org/semeval2016/task5/) and [GERestaurant](https://aclanthology.org/2024.konvens-main.14/) terms before use.
3. Arrange access to unsloth/llama-3-8b-bnb-4bit and the retrievers BAAI/bge-base-en-v1.5 (English) or sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (German). Model and dataset terms apply separately.
4. Build the guideline memory before launching cross-validation.

```bash
python scripts/build_approach_b_memory.py --dataset rest-16 --task acsa --lang en --guidelines_only
python scripts/run_approach_b_cv.py --dataset rest-16 --task acsa --lang en --low_resource_setting 50 --splits 1
```

To run the complete three-seed comparison after building the English guidelines, use

```sh
python scripts/run_approach_b_cv.py --dataset rest-16 --task acsa --lang en --low_resource_setting 50 --seeds 42 100 202
```

The single-fold example above trains and evaluates one fold. Remove `--splits 1` for all five. Use 0 for all training data, or the nominal settings 50, 500 or 1000 for reduced training sets. For German, use `--dataset GERestaurant --lang en` in both commands to retain the English instructions. Defaults retrieve three guidelines with training dropout of 0.2. The runner reuses completed summaries in results/approach_b/. Use `--force` to rerun.

## Source guide

- [scripts](scripts/) contains the memory builder, retriever benchmark, training, evaluation, cross-validation and reproduction tools.
- [src/utils](src/utils/) contains prompts, preprocessing, scoring and experimental modules.
- [analysis](analysis/) contains audit and replay scripts for existing runs. These and the optional notebook builders may require local artifacts or extra packages such as Unsloth.

## Attribution and license

Modified on 2026-12-30 for this independent distribution. Based on [Fehle et al.’s implementation](https://github.com/JakobFehle/Fine-Tuning-LLMs-for-ABSA/tree/ccb7736e971c5999a09489de79cdbe1d1b265068). The original authors retain rights to their work. This distribution retains upstream utilities and prompt templates, changes ACD bracket validation in evaluation.py and removes the end-of-sequence token from test prompts in preprocessing.py. It adds guideline retrieval, adapter training and evaluation, paired fold comparisons and error analysis. The upstream baseline suites and experiment archives are omitted.

Distributed under the [GNU General Public License version 3](LICENSE), without warranty. No datasets or model weights are bundled.

Please cite the base study when using this work.

Jakob Fehle, Udo Kruschwitz, Nils Constantin Hellwig and Christian Wolff (2026). *Leveraging fine-tuning of large language models for aspect-based sentiment analysis in resource-scarce environments*. Knowledge-Based Systems 336, 115277.
