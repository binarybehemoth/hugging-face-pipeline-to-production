import datasets
import psutil
from datasets import load_dataset

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
proc = psutil.Process()

for keep in (False, True):
    m0 = proc.memory_full_info()
    ds = load_dataset("stanfordnlp/imdb", keep_in_memory=keep,
                      split="train+test+unsupervised")
    m1 = proc.memory_full_info()
    block = type(ds.data.blocks[0][0]).__name__
    print(f"keep_in_memory={keep!s:5} {block:17}"
          f" private +{(m1.uss - m0.uss) / 2**20:.0f} MB")
    del ds
