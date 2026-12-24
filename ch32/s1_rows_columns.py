import time

import datasets
from datasets import load_dataset

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
ds = load_dataset("cornell-movie-review-data/rotten_tomatoes",
                  split="train")
print(type(ds[0]).__name__, type(ds[:3]).__name__,
      type(ds["text"]).__name__, len(ds["text"]))
reads = {"ds['text'][:]": lambda: ds["text"][:],
         "list(column)": lambda: list(ds["text"]),
         "iter(1000)": lambda: list(ds.iter(1000))}
for name, read in reads.items():
    t = time.perf_counter()
    read()
    print(f"{name:13} {(time.perf_counter() - t) * 1000:.1f} ms")
