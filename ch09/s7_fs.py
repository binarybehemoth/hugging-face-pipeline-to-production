import time

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

fs = HfFileSystem(token=False)
files = fs.glob("datasets/stanfordnlp/imdb/**/*.parquet")
print(len(files), "files; the last,", files[-1].split("/")[-1])
print(f"has {fs.size(files[-1]):,} bytes")

start = time.perf_counter()
with fs.open(files[-1], "rb", cache_type="none") as f:
    meta = pq.ParquetFile(f).metadata
took = time.perf_counter() - start
print(f"{meta.num_rows:,} rows,", meta.num_row_groups,
      "row groups, columns", meta.schema.names, f"{took:.1f} s")
