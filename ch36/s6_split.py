import random

from datasets import Dataset
from sklearn.model_selection import GroupShuffleSplit

from lantern import data

rows = data.qa()
random.Random(0).shuffle(rows)
seen = {r["passage_id"] for r in rows[:700]}
hits = sum(r["passage_id"] in seen for r in rows[800:])
print(f"random 700/100/100: {hits} of 100 test questions on "
      "train passages")

ds = Dataset.from_list(data.qa())
groups = ds["passage_id"][:]
cut = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
a, b = next(cut.split(groups, groups=groups))
train, test = ds.select(a), ds.select(b)
shared = set(train["passage_id"]) & set(test["passage_id"])
print(f"GroupShuffleSplit: {len(train)} / {len(test)} pairs, "
      f"{len(shared)} passages shared")
