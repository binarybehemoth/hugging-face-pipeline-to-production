import datasets
from datasets import load_dataset

from lantern import show

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

dd = load_dataset("cornell-movie-review-data/rotten_tomatoes")
print(type(dd).__name__, {k: v.num_rows for k, v in dd.items()})
train = dd["train"]
for name, feature in train.features.items():
    print(f"{name:5}  {feature}")
row = train[0]
print(row["label"], show.cut(row["text"], 58))
print(train.features["label"].int2str(row["label"]))
print(type(train.data).__name__, f"{train.data.nbytes:,} bytes")
