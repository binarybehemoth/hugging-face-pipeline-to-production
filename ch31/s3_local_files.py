import datasets
from datasets import load_dataset

from lantern import data, show

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

files = {split: str(data.path(f"tickets/{split}.jsonl"))
         for split in ("train", "validation", "test")}
tickets = load_dataset("json", data_files=files)
print({name: ds.num_rows for name, ds in tickets.items()})
print(tickets["train"].features["label"],
      tickets["train"].features["order_id"])

products = load_dataset("csv", split="train",
                        data_files=str(data.path("products.csv")))
print(products.num_rows, products.features["price"],
      products.features["clearance"], products.features["sku"])

handbook = load_dataset(
    "text", split="train", sample_by="document",
    data_files=str(data.path("handbook") / "*.md"))
print(handbook.num_rows, "documents;",
      show.cut(repr(handbook[0]["text"]), 44))
