import datasets
from datasets import ClassLabel, load_dataset
from transformers import AutoTokenizer

from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
files = {s: str(data.path(f"tickets/{s}.jsonl"))
         for s in ("train", "validation", "test")}
raw = load_dataset("json", data_files=files)
labels = ClassLabel(names=list(data.LABELS))
raw = raw.cast_column("label", labels)
tok = AutoTokenizer.from_pretrained(
    "distilbert/distilbert-base-uncased")


def tokenize(batch):
    return tok(batch["text"], truncation=True, max_length=128)


drop = [c for c in raw["train"].column_names if c != "label"]
enc = raw.map(tokenize, batched=True, remove_columns=drop)
print({split: d.num_rows for split, d in enc.items()})
print(enc["train"].column_names)
lengths = [len(ids) for ids in enc["train"]["input_ids"]]
mean = sum(lengths) / len(lengths)
print(f"tokens per ticket: mean {mean:.1f}, max {max(lengths)}")
