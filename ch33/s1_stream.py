import pyarrow as pa
import pyarrow.dataset as pds
from datasets import load_dataset
from huggingface_hub import hf_file_system

fetch = hf_file_system.HfFileSystemFile._fetch_range
got = []                             # one entry per range request


def counted(self, start, end):
    got.append(end - start)
    return fetch(self, start, end)


hf_file_system.HfFileSystemFile._fetch_range = counted
small = pds.ParquetFragmentScanOptions(
    cache_options=pa.CacheOptions(range_size_limit=1 << 20))
ds = load_dataset("roneneldan/TinyStories", split="train",
                  streaming=True, fragment_scan_options=small)
print(type(ds).__name__, ds.num_shards, "shards", ds.features)
rows = iter(ds)
for i in range(3000):
    text = next(rows)["text"]
    if i in (0, 2999):
        print(f"row {i + 1:5,}: {sum(got) / 1e6:4.1f} MB in"
              f" {len(got)} requests, {text[:20]!r}")
rows.close()                         # closes the remote file
