import datasets
from datasets import load_dataset

from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

folder = data.path("tickets")
one = load_dataset("json", data_files=str(folder / "*.jsonl"))
print("glob:    ", {k: v.num_rows for k, v in one.items()})
by_name = load_dataset("json", data_dir=str(folder))
print("data_dir:", {k: v.num_rows for k, v in by_name.items()})
