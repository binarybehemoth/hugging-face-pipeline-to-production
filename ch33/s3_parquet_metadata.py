import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfFileSystem

from ch33.meter import got           # the counter of s1_stream.py

path = ("datasets/wikimedia/wikipedia/20231101.simple/"
        "train-00000-of-00001.parquet")
with HfFileSystem().open(path, "rb") as f:
    md = pq.ParquetFile(f).metadata
print(f"{md.num_rows:,} rows, {md.num_row_groups} row groups,",
      f"footer fetched: {sum(got) / 1e6:.2f} MB")
title = md.row_group(0).column(2).statistics
print(f"titles in group 0: {title.min!r} to {title.max!r}")

got.clear()
titles = load_dataset(
    "wikimedia/wikipedia", "20231101.simple", split="train",
    streaming=True, columns=["title"],
    storage_options={"hf": {"block_size": 1 << 16}})
n = sum(1 for _ in titles.take(5000))
print(f"{n:,} titles: {sum(got) / 1e6:.2f} MB fetched")
