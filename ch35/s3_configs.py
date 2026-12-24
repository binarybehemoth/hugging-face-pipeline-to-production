import shutil

import datasets
from datasets import get_dataset_config_names, load_dataset
from huggingface_hub import DatasetCardData

import lantern

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
repo = lantern.work("ch35/larch-tickets")           # from s1
cache = lantern.work("ch35/cache-s3")
shutil.rmtree(cache)                  # changed files, new cache
train = load_dataset(str(repo), split="train",
                     cache_dir=str(cache))
channels = ("email", "chat", "form")
folder = repo / "by_channel"
folder.mkdir(exist_ok=True)
for channel in channels:
    rows = train.filter(lambda row: row["channel"] == channel)
    rows.to_parquet(str(folder / f"{channel}.parquet"))

card = DatasetCardData(license="cc-by-4.0", configs=[
    {"config_name": "default", "default": True, "data_files": [
        {"split": s, "path": f"data/{s}-*"}
        for s in ("train", "validation", "test")]},
    {"config_name": "by_channel", "data_files": [
        {"split": c, "path": f"by_channel/{c}.parquet"}
        for c in channels]}])
(repo / "README.md").write_text(f"---\n{card.to_yaml()}\n---\n",
                                encoding="utf-8")

print(get_dataset_config_names(str(repo)))
for name in (None, "by_channel"):
    dd = load_dataset(str(repo), name, cache_dir=str(cache))
    print(name, {s: d.num_rows for s, d in dd.items()})
