import time

import datasets
from datasets import load_dataset

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
ds = load_dataset("cornell-movie-review-data/rotten_tomatoes",
                  split="train")


def count_row(row):
    return {"n_words": len(row["text"].split())}


def count_batch(batch):
    return {"n_words": [len(t.split()) for t in batch["text"]]}


for fn, batched in ((count_row, False), (count_batch, True)):
    t = time.perf_counter()
    out = ds.map(fn, batched=batched, load_from_cache_file=False)
    print(f"{fn.__name__}: {time.perf_counter() - t:.2f} s",
          out.features["n_words"])
