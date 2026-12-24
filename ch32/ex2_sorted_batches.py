import datasets
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding

from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
path = str(data.path("tickets/train.jsonl"))
ds = load_dataset("json", data_files=path, split="train")
tok = AutoTokenizer.from_pretrained(
    "distilbert/distilbert-base-uncased")
enc = ds.map(lambda b: tok(b["text"], truncation=True),
             batched=True, remove_columns=ds.column_names)
enc = enc.map(lambda b: {"n": [len(x) for x in b["input_ids"]]},
              batched=True)
collate = DataCollatorWithPadding(tok)
for name, d in (("file order", enc), ("sorted", enc.sort("n"))):
    d = d.remove_columns(["n"])
    loader = DataLoader(d, batch_size=16, collate_fn=collate)
    widths = [b["input_ids"].shape[1] for b in loader]
    print(f"{name:10} mean width {sum(widths) / len(widths):.1f}")
