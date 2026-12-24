import time

import datasets
from datasets import load_dataset

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
ds = load_dataset("cornell-movie-review-data/rotten_tomatoes",
                  split="train")


def count_batch(batch):
    return {"n_words": [len(t.split()) for t in batch["text"]]}


sizes = [1, 4, 16, 64, 256, 1000, 4000, 8530]
seconds = []
for size in sizes:
    best = float("inf")
    for _ in range(3):                  # best of three runs
        t = time.perf_counter()
        ds.map(count_batch, batched=True, batch_size=size,
               keep_in_memory=True)
        best = min(best, time.perf_counter() - t)
    seconds.append(best)
    print(f"batch_size={size:5}  {best:.3f} s")
