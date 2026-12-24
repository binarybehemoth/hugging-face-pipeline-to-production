import shutil

import datasets
from datasets import Dataset, load_dataset

import lantern

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
folder = lantern.work("ch32/larch-mini")    # a dataset repository
cache = lantern.work("ch32/cache")          # a private cache
shutil.rmtree(cache, ignore_errors=True)
(folder / "README.md").write_text(
    "---\nconfigs:\n- config_name: default\n  data_files:\n"
    "  - split: train\n    path: data/train.parquet\n---\n")
parquet = str(folder / "data" / "train.parquet")
rows = lantern.data.tickets("train")
kw = {"split": "train", "cache_dir": str(cache)}
for n in (100, 150):                        # two nightly exports
    Dataset.from_list(rows[:n]).to_parquet(parquet)
    a = load_dataset(str(folder), **kw).num_rows
    b = load_dataset("parquet", data_files=parquet, **kw).num_rows
    print(f"wrote {n}: folder gives {a}, parquet builder {b}")
