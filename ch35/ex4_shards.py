import shutil

import datasets
from datasets import load_dataset
from datasets.utils.py_utils import convert_file_size_to_int

import lantern

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
repo = lantern.work("ch35/larch-tickets")           # from s1
train = load_dataset(str(repo), split="train",
                     cache_dir=str(lantern.work("ch35/cache")))
print(f"Arrow bytes of train: {train.data.nbytes:,}")
for size in ("500MB", "100KB"):
    limit = convert_file_size_to_int(size)      # bytes
    n = int(train.data.nbytes / limit) + 1
    print(f"max_shard_size={size!r}: {n} shard(s)")

out = lantern.work("ch35/ex4-sharded")
shutil.rmtree(out)
(out / "data").mkdir(parents=True)
for i in range(n):                    # n of the last size
    shard = train.shard(num_shards=n, index=i, contiguous=True)
    name = f"data/train-{i:05d}-of-{n:05d}.parquet"
    shard.to_parquet(str(out / name))
    print(f"{name}  {shard.num_rows} rows"
          f"  {(out / name).stat().st_size:,} bytes")
back = load_dataset(str(out), cache_dir=str(out / "cache"))
print({split: ds.num_rows for split, ds in back.items()})
