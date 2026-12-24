import shutil

import datasets
from datasets import get_dataset_config_names, load_dataset
from huggingface_hub import DatasetCard

import lantern

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
repo = lantern.work("ch35/ex1-tickets")      # a copy of s1 + s3
shutil.rmtree(repo)
shutil.copytree(lantern.work("ch35/larch-tickets"), repo)
cache = lantern.work("ch35/cache-ex1")
shutil.rmtree(cache)                    # new files, new cache
folder = repo / "urgent"
folder.mkdir()
for split in ("train", "validation", "test"):
    ds = load_dataset(str(repo), split=split,
                      cache_dir=str(cache))
    rows = ds.filter(lambda row: row["priority"] == "urgent")
    rows.to_parquet(str(folder / f"{split}.parquet"))

card = DatasetCard.load(repo / "README.md")
card.data.configs.append({"config_name": "urgent", "data_files": [
    {"split": s, "path": f"urgent/{s}.parquet"}
    for s in ("train", "validation", "test")]})
card.save(repo / "README.md")

print(get_dataset_config_names(str(repo)))
urgent = load_dataset(str(repo), "urgent", cache_dir=str(cache))
sizes = {s: d.num_rows for s, d in urgent.items()}
print(sizes, "total", sum(sizes.values()))
