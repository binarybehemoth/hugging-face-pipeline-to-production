import time

import datasets
from datasets import load_dataset

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
ds = load_dataset("cornell-movie-review-data/rotten_tomatoes",
                  split="train")

short = ds.filter(lambda row: len(row["text"]) < 40)
mixed = ds.shuffle(seed=0)
flat = mixed.flatten_indices()
print(short.num_rows, mixed["label"][:8], mixed._indices.num_rows)
for name, d in (("in order", ds), ("shuffled", mixed),
                ("flattened", flat)):
    t = time.perf_counter()
    d["text"][:]
    ms = (time.perf_counter() - t) * 1000
    print(f"read all, {name}: {ms:.0f} ms")
