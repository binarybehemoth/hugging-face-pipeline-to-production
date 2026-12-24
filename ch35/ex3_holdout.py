import shutil

import datasets
from datasets import get_dataset_split_names, load_dataset

import lantern
from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
root = lantern.work("ch35/ex3")
shutil.rmtree(root)
root.mkdir()
for name, split in (("train", "train"), ("test", "test"),
                    ("holdout", "validation")):
    rows = load_dataset("json", split="train", data_files=str(
        data.path(f"tickets/{split}.jsonl")))
    rows.select_columns(["text", "label"]).to_csv(
        str(root / f"{name}.csv"), index=False)
print("without YAML:", get_dataset_split_names(str(root)))

(root / "README.md").write_text("""---
configs:
- config_name: default
  data_files:
  - split: train
    path: train.csv
  - split: test
    path: test.csv
  - split: holdout
    path: holdout.csv
---
""", encoding="utf-8")
print("with YAML:   ", get_dataset_split_names(str(root)))
dd = load_dataset(str(root), cache_dir=str(root / ".cache"))
print({split: ds.num_rows for split, ds in dd.items()})
