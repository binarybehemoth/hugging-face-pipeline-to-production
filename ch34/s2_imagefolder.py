import shutil
from pathlib import Path

import datasets
from datasets import Image, load_dataset

import lantern
from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

root = lantern.work("ch34/photos")
shutil.rmtree(root, ignore_errors=True)
for p in data.photos():                # 24 generated photos
    folder = root / "train" / p["category"]
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(p["path"], folder / p["file"])

ds = load_dataset("imagefolder", data_dir=str(root))
train = ds["train"]
print(len(train), train.features["label"].names[:3], "...")
print(train[0]["label"], train[0]["image"].size)
cell = train.cast_column("image", Image(decode=False))[0]["image"]
print("bytes:", cell["bytes"], "| path:", Path(cell["path"]).name)
