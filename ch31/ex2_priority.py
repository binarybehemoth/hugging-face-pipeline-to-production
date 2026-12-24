import datasets
from datasets import ClassLabel, load_dataset

from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

path = str(data.path("tickets/train.jsonl"))
train = load_dataset("json", data_files=path, split="train")
priority = ClassLabel(names=["low", "normal", "urgent"])
typed = train.cast_column("priority", priority)
print(typed.features["priority"])
print("urgent ->", priority.str2int("urgent"))
ids = list(typed["priority"])
print({n: ids.count(i) for i, n in enumerate(priority.names)})
