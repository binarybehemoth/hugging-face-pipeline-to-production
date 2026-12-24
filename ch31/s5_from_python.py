from pathlib import Path

import datasets
import pandas as pd
from datasets import Dataset

from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

rows = data.tickets("train")
ds = Dataset.from_list(rows)
print("from_list:", len(ds), "rows; cache files:", ds.cache_files)

df = pd.DataFrame(rows)
refunds = df[df["label"] == "refund"]
ds = Dataset.from_pandas(refunds)
print("from_pandas:", ds.column_names[-1])
ds = Dataset.from_pandas(refunds, preserve_index=False)
print("preserve_index=False:", ds.num_columns, "columns")


def ticket_texts(split):
    for row in data.tickets(split):
        yield {"text": row["text"], "label": row["label"]}


gen = Dataset.from_generator(ticket_texts,
                             gen_kwargs={"split": "test"})
print("from_generator:", len(gen), "rows in",
      Path(gen.cache_files[0]["filename"]).name)
