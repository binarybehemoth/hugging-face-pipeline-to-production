from collections import Counter

import datasets
from datasets import ClassLabel, load_dataset

from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
path = str(data.path("tickets/train.jsonl"))
ds = load_dataset("json", data_files=path, split="train")
ds = ds.cast_column("label", ClassLabel(names=list(data.LABELS)))


def shares(d):
    n = Counter(d["label"])
    pct = [100 * n[i] / len(d) for i in range(8)]
    return " ".join(f"{p:4.1f}" for p in pct)


print("% of rows ", " ".join(f"{s[:4]:>4}" for s in data.LABELS))
print("all       ", shares(ds))
for name, strat in (("random", None), ("stratified", "label")):
    test = ds.train_test_split(test_size=0.2, seed=0,
                               stratify_by_column=strat)["test"]
    print(f"{name:10}", shares(test))
