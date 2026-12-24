from collections import Counter

from transformers import AutoTokenizer

from ch38.router import MODEL_ID, ticket_splits
from lantern import data, show

rows = {s: data.tickets(s) for s in ("train", "validation",
                                     "test")}
print({s: len(r) for s, r in rows.items()}, "wrong labels:",
      sum(t["noisy"] for t in rows["train"]))
counts = Counter(t["label"] for t in rows["train"]).most_common()
show.say("train: " + ", ".join(f"{k} {n}" for k, n in counts))
ticket = rows["train"][3]
show.say(f'{ticket["id"]} {ticket["label"]}: {ticket["text"]}')

tok = AutoTokenizer.from_pretrained(MODEL_ID)
splits = ticket_splits(tok)
train = splits["train"]
feature = train.features["label"]
print(train.column_names, train[3]["label"], "->",
      feature.int2str(train[3]["label"]))
lengths = [len(ids) for ids in train["input_ids"]]
mean = sum(lengths) / len(lengths)
print(f"tokens per ticket: mean {mean:.1f}, max {max(lengths)}")
