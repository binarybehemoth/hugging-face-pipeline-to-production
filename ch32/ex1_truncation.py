import datasets
from datasets import load_dataset
from transformers import AutoTokenizer

from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()
path = str(data.path("tickets/train.jsonl"))
ds = load_dataset("json", data_files=path, split="train")
tok = AutoTokenizer.from_pretrained(
    "distilbert/distilbert-base-uncased")
for max_length in (128, 32):
    enc = ds.map(lambda b: tok(b["text"], truncation=True,
                               max_length=max_length),
                 batched=True, remove_columns=ds.column_names)
    cut = sum(len(ids) == max_length for ids in enc["input_ids"])
    print(f"max_length={max_length}: {cut} of {len(enc)} truncated"
          f" ({100 * cut / len(enc):.1f}%)")
