# Validation error memory

The error bank contains review text. Generate it locally for the English error-memory ablation after [preparing the data and training the baseline adapter](../../../REPRODUCING.md).

From the repository root, run

```sh
python scripts/build_guideline_memory.py --dataset rest-16 --task acsa --lang en --split 0
```

This uses the validation partition and writes `outputs/aspect_contrastive_raft/error_memory_rest-16_acsa_split0_lr0.jsonl`. The original run produced six records. Different baseline predictions may change the count.

The main comparisons use guidelines alone. The ablation runner explicitly requests two error examples. Use a separate checkout for ablations as described in the guide to keep the CV models separate. The validation set may overlap CV partitions, so treat the error-memory comparison as exploratory.
