import datasets
from datasets import (ClassLabel, Dataset, Features, Json, List,
                      Value, load_dataset)

from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

path = str(data.path("tickets/train.jsonl"))
train = load_dataset("json", data_files=path, split="train")
labels = ClassLabel(names=list(data.LABELS))
typed = train.cast_column("label", labels)
print(typed[0]["label"], labels.int2str(2),
      labels.str2int("defect"), labels.num_classes)
alpha = train.class_encode_column("label").features["label"]
print("class_encode_column:", alpha.names[:3], "...")

calls = [{"order_id": "LL-48213"}, {"name": "spark 2 stove"}]
loose = Dataset.from_list([{"args": a} for a in calls])
print("no Json():", loose[0]["args"])
features = Features({"tokens": List(Value("string")),
                     "args": Json()})
rows = [{"tokens": ["track", "LL-48213"], "args": calls[0]},
        {"tokens": ["spark", "2", "stove"], "args": calls[1]}]
ds = Dataset.from_list(rows, features=features)
print("Json():", ds[0]["args"], ds[1]["args"])
print(ds.features["tokens"], ds.data.schema.field("args").type)
