# Published results

All scores are under [aspect_contrastive_raft](aspect_contrastive_raft/).

| Folder | Contents |
|---|---|
| [cross_validation](aspect_contrastive_raft/cross_validation/) | Eight fold tables and their eight aggregate summaries. The two-seed comparison contains 10 paired runs and the three-seed comparison contains 15. |
| [evaluations](aspect_contrastive_raft/evaluations/) | 91 summaries and 91 category tables, including seven official tests and four ablations |
| [retriever_benchmarks](aspect_contrastive_raft/retriever_benchmarks/) | 44 comparisons of lexical, dense and fine-tuned retrieval |
| [guidelines](aspect_contrastive_raft/guidelines/) | English and German category definitions and boundary rules |
| [error_memory](aspect_contrastive_raft/error_memory/) | Instructions for generating the validation error bank locally |

In filenames, `orig` marks the official split, `split1` through `split5` mark CV folds and `lr` gives the training-data regime. Seed 42 has no suffix. Additional seeds use `_s100` and `_s202`. The ablations use `inference_only_rag`, `raft_k3_drop02` and `_bal`. The English full-data official No-RAG summary was unavailable.

Run `python scripts/replay_metrics.py` from the repository root to check the [file digests](aspect_contrastive_raft/checksums.json) and recalculate all eight CV summaries. New runs write to `outputs/aspect_contrastive_raft/` and save adapters under `models/aspect_contrastive_raft/`. Both directories stay local.
