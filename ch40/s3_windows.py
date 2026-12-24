import numpy as np

from ch40.squad import (MAX_LEN, eval_windows, subsets, tok,
                        train_windows)
from lantern import show

train, val = subsets()
tr = train.map(train_windows, batched=True,
               remove_columns=train.column_names)
ev = val.map(eval_windows, batched=True,
             remove_columns=val.column_names)
absent = sum(s == 0 for s in tr["start_positions"])
print(f"train: {len(train):,} questions -> {len(tr):,} windows,"
      f" {absent} without the answer")
print(f"validation: {len(val)} questions -> {len(ev)} windows")
n = [len(ids) for ids in tok(list(val["context"]))["input_ids"]]
print(f"context tokens: mean {np.mean(n):.0f}, max {max(n)},"
      f" {sum(x > MAX_LEN for x in n)} longer than {MAX_LEN}")

long = next(ex for ex in train
            if len(tok(ex["context"])["input_ids"]) > 450)
one = train_windows({k: [v] for k, v in long.items()})
show.say(f"question ({len(tok.tokenize(long['context']))}"
         f" context tokens): {long['question']}")
for i, ids in enumerate(one["input_ids"]):
    s, e = one["start_positions"][i], one["end_positions"][i]
    print(f"window {i}: {len(ids)} tokens, answer tokens {s}-{e}"
          f" = {tok.decode(ids[s:e + 1])!r}")
print("gold:", repr(long["answers"]["text"][0]))
