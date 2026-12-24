import shutil

import datasets
from datasets import ClassLabel, load_dataset
from huggingface_hub import DatasetCardData

import lantern
from lantern import data, show

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
repo = lantern.work("ch35/larch-tickets")
cache = lantern.work("ch35/cache")
for folder in (repo, cache):              # fresh every run (31.9)
    shutil.rmtree(folder, ignore_errors=True)
(repo / "data").mkdir(parents=True)

files = {s: str(data.path(f"tickets/{s}.jsonl"))
         for s in ("train", "validation", "test")}
dd = load_dataset("json", data_files=files)
dd = dd.cast_column("label", ClassLabel(names=list(data.LABELS)))
for split, ds in dd.items():
    name = f"data/{split}-00000-of-00001.parquet"
    ds.to_parquet(str(repo / name))
    print(f"{name:38}{ds.num_rows:>6,} rows"
          f"{(repo / name).stat().st_size:>9,} bytes")

card = DatasetCardData(license="cc-by-4.0", configs=[{
    "config_name": "default",
    "data_files": [{"split": s, "path": f"data/{s}-*"}
                   for s in dd]}])
(repo / "README.md").write_text(f"---\n{card.to_yaml()}\n---\n",
                                encoding="utf-8")
print(card.to_yaml())

back = load_dataset(str(repo), cache_dir=str(cache))
print({split: ds.num_rows for split, ds in back.items()})
show.say(str(back["train"].features["label"]))
