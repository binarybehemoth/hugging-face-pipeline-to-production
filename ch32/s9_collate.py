import datasets
from datasets import ClassLabel, load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding

from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
path = str(data.path("tickets/train.jsonl"))
ds = load_dataset("json", data_files=path, split="train")
ds = ds.cast_column("label", ClassLabel(names=list(data.LABELS)))
ds = ds.select_columns(["text", "label"])
tok = AutoTokenizer.from_pretrained(
    "distilbert/distilbert-base-uncased")
enc = ds.map(lambda b: tok(b["text"], truncation=True),
             batched=True, remove_columns=["text"])

collate = DataCollatorWithPadding(tok)
loader = DataLoader(enc, batch_size=16, collate_fn=collate)
batch = next(iter(loader))
for name, t in batch.items():
    print(f"{name:15}", tuple(t.shape), t.dtype)
real = batch["attention_mask"].sum(dim=1)
print("real tokens    ", real[:8].tolist())
widths = [b["input_ids"].shape[1] for b in loader]
mean = sum(widths) / len(widths)
print(f"{len(widths)} batches, mean width {mean:.1f}")
