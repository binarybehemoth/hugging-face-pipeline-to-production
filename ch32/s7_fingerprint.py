import time

import datasets
from datasets import load_dataset

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
ds = load_dataset("cornell-movie-review-data/rotten_tomatoes",
                  split="train")
LIMIT = 40


def flag_short(row):
    return {"short": len(row["text"].split()) < LIMIT}


def timed(fn, **kwargs):
    t = time.perf_counter()
    out = ds.map(fn, **kwargs)
    return out._fingerprint, f"{time.perf_counter() - t:.3f} s"


print("computed ", *timed(flag_short, load_from_cache_file=False))
print("again    ", *timed(flag_short))
LIMIT = 20
print("LIMIT=20 ", *timed(flag_short, load_from_cache_file=False))
