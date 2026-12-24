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


def timed(label, **kwargs):
    t = time.perf_counter()
    out = ds.map(flag_short, **kwargs)
    print(f"{label:24} {time.perf_counter() - t:.3f} s",
          len(out.cache_files), "cache file(s)")


timed("first call")
timed("same call (cache hit)")
timed("load_from_cache_file=False", load_from_cache_file=False)
timed("writer_batch_size=500", writer_batch_size=500)
timed("keep_in_memory=True", keep_in_memory=True)
