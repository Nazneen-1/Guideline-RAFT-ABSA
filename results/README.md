# Experiment results

| Files | Contents |
|---|---|
| [Cross-validation](../metrics/) | Eight sets of fold scores (CSV) and aggregate statistics (JSON) |
| [Evaluation outputs](reference/evals/) | 91 run summaries and 91 category-level tables, including seven official tests and four ablations |
| [Retriever benchmarks](reference/) | 44 JSON reports comparing lexical, dense and fine-tuned retrieval |
| [Guidelines](approach_b/) | English and German category definitions and boundary rules |

In evaluation filenames, `orig` means official test split, `split1` through `split5` identify the CV fold, and `lr` indicates the training-data regime. Seed 42 has no suffix. Look for `_s100` or `_s202` for the other seeds. The ablations use `inference_only_rag`, `raft_k3_drop02` and `_bal`. The English full-data official No-RAG summary was unavailable.

Run `python scripts/replay_metrics.py` from the project root to check individual files against [the archive](../metrics/reference.json) and recompute the CV summaries. New training runs write under `results/approach_b/`, separate from published scores, so archived runs cannot cause training to be skipped.
