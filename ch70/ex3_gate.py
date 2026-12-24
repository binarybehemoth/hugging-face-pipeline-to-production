"""Exercise 3: a faithfulness gate on the answers of s6_abstain.py.
A reply whose tag names no passage shown becomes the refusal."""
import json

import lantern
from ch70.search import check, tally
from lantern import data

gold = data.questions()
for name in ("Qwen", "360M"):
    res = json.loads(lantern.work(f"ch70/answers-{name}.json")
                     .read_text(encoding="utf-8"))
    gated = [r if r["refused"] or r["faithful"]
             else check(r["question"], None, r["passages"])
             for r in res]
    before, after = tally(res, gold), tally(gated, gold)
    print(name, "before:", before)
    print(name, "after: ", after)
    wrong = sum(not r["refused"] and not r["faithful"]
                for r, q in zip(res, gold) if q["doc_ids"])
    print(f"  {wrong} answerable replies gated; right tags kept"
          f" {after['right']} of {before['right']}")
