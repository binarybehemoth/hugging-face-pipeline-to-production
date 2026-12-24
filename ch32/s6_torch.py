import datasets
from datasets import ClassLabel, load_dataset
from transformers import AutoTokenizer

from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
path = str(data.path("tickets/validation.jsonl"))
ds = load_dataset("json", data_files=path, split="train")
ds = ds.cast_column("label", ClassLabel(names=list(data.LABELS)))
ds = ds.select_columns(["text", "label"])
tok = AutoTokenizer.from_pretrained(
    "distilbert/distilbert-base-uncased")
enc = ds.map(lambda b: tok(b["text"], truncation=True),
             batched=True)

pt = enc.with_format("torch", columns=["input_ids", "label"],
                     output_all_columns=True)
row = pt[0]
print(row["input_ids"].dtype, row["label"], type(row["text"]))
ids, labels = pt[:3]["input_ids"], pt[:3]["label"]
print(type(ids).__name__, [tuple(t.shape) for t in ids], labels)
