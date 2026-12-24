import json
import shutil

import datasets
from datasets import load_dataset

import lantern
from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

root = lantern.work("ch34/ex3")
shutil.rmtree(root, ignore_errors=True)
root.mkdir(parents=True)
with open(root / "metadata.jsonl", "w", encoding="utf-8") as f:
    for p in data.photos()[:10]:          # stand-ins for your photos
        shutil.copy(p["path"], root / p["file"])
        row = {"file_name": p["file"], "caption": p["caption"],
               "tags": [p["category"], "generated"]}
        f.write(json.dumps(row) + "\n")
ds = load_dataset("imagefolder", data_dir=str(root), split="train")
print(len(ds), ds.features["tags"], ds[0]["tags"])
