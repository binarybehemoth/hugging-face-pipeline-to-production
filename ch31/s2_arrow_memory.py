import os

import datasets
import psutil
from datasets import load_dataset

from lantern import hw

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
proc = psutil.Process()


def step(name, fn):
    m0 = proc.memory_full_info()
    with hw.Timer() as t:
        result = fn()
    m1 = proc.memory_full_info()
    print(f"{name:12} {t.seconds * 1000:8.1f} ms"
          f" {(m1.rss - m0.rss) / 2**20:+8.0f} MB"
          f" {(m1.uss - m0.uss) / 2**20:+8.0f} MB")
    return result


print(f"{'step':12}{'time':>12}{'resident':>12}{'private':>12}")
ds = step("open", lambda: load_dataset(
    "stanfordnlp/imdb", split="train+test+unsupervised"))
row = step("one row", lambda: ds[50_000])
chars = step("read all", lambda: sum(
    len(text) for batch in ds.iter(batch_size=1000)
    for text in batch["text"]))
rows = step("to_list()", ds.to_list)
half = step("select", lambda: ds.select(range(0, len(ds), 2)))
mb = sum(os.path.getsize(f["filename"]) for f in ds.cache_files)
print(f"{len(ds):,} rows, {len(ds.cache_files)} Arrow files,",
      f"{mb / 2**20:.0f} MB; index {half._indices.nbytes:,} B")
