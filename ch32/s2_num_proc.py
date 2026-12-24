import time

from datasets import load_dataset
from transformers import AutoTokenizer

from lantern import data

tok = AutoTokenizer.from_pretrained(
    "distilbert/distilbert-base-uncased")


def tokenize(batch):
    return tok(batch["text"], truncation=True, max_length=128)


if __name__ == "__main__":
    path = str(data.path("tickets/train.jsonl"))
    ds = load_dataset("json", data_files=path, split="train")
    for n in (None, 2, 4):
        t = time.perf_counter()
        ds.map(tokenize, batched=True, num_proc=n,
               keep_in_memory=True)
        print(f"num_proc={n}: {time.perf_counter() - t:.1f} s")
