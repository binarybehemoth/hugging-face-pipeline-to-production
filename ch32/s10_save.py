import shutil

import datasets
from datasets import ClassLabel, load_dataset, load_from_disk

import lantern
from lantern import data, show

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
files = {s: str(data.path(f"tickets/{s}.jsonl"))
         for s in ("train", "validation")}
dd = load_dataset("json", data_files=files)
dd = dd.cast_column("label", ClassLabel(names=list(data.LABELS)))
out = lantern.work("ch32/saved")
shutil.rmtree(out, ignore_errors=True)

dd.save_to_disk(str(out / "arrow"))
back = load_from_disk(str(out / "arrow"))
arrow = next((out / "arrow" / "train").glob("*.arrow"))
rows = [{"format": "arrow", "bytes": arrow.stat().st_size,
         "label": type(back["train"].features["label"]).__name__}]
for fmt in ("parquet", "json", "csv"):
    f = out / f"train.{fmt}"
    getattr(dd["train"], f"to_{fmt}")(str(f))
    again = load_dataset(fmt, data_files=str(f), split="train",
                         cache_dir=str(out / "cache"))
    rows.append({"format": fmt, "bytes": f.stat().st_size,
                 "label": type(again.features["label"]).__name__})
show.table(rows)
