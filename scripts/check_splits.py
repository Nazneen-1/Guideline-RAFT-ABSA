"""Validate prompt construction for both languages without model access."""
from types import SimpleNamespace
import pandas as pd
from approach_b_utils import load_approach_b_dataset, createPrompts

for ds, lang in [("rest-16", "en"), ("GERestaurant", "en")]:
    for size in [0, 50, 500, 1000]:
        counts = []
        for fold in range(6):
            train, test, _ = load_approach_b_dataset("data", ds, size, "acsa", fold, fold == 0)
            cfg = SimpleNamespace(dataset=ds, task="acsa", lang=lang, prompt_style="basic")
            a, b, c = createPrompts(train, test, cfg)
            assert len(a) == len(train) > 0 and len(b) == len(c) == len(test) > 0
            if size == 50:
                assert len(a) == (40 if fold else 50)
            counts.append((len(a), len(b)))
        print("Verified", ds, size, counts)

# Regenerate all three subsamples with an independent read of each source TSV.
for fold in range(1, 6):
    pool = pd.read_csv(f"data/rest-16/split_{fold}/train_500.tsv", sep="\t")
    seen = set()
    for seed in (42, 100, 202):
        train, test, _ = load_approach_b_dataset("data", "rest-16", 50, "acsa", fold, seed=seed)
        expected = pool.sample(n=40, random_state=seed)
        if list(train["text"]) != list(expected["text"]):
            raise ValueError((seed, fold, "sample mismatch"))
        seen.add(frozenset(train.index))
    if len(seen) != 3:
        raise ValueError(f"Duplicate subsets in fold {fold}")
print("Verified 15 seeded training subsets")
