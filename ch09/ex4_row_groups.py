import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

fs = HfFileSystem(token=False)
path = "datasets/stanfordnlp/imdb/plain_text/train-00000-of-00001.parquet"
with fs.open(path, "rb", cache_type="none") as f:
    meta = pq.ParquetFile(f).metadata
rows = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
print(f"{fs.size(path):,} bytes, {meta.num_rows:,} rows in",
      f"{meta.num_row_groups} row groups")
print("rows per group:", rows[:5], "...", rows[-2:])
print("smallest", min(rows), "largest", max(rows))
