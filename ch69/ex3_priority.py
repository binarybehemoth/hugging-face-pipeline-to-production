"""Exercise 3: a priority rule from handbook document hb-050,
scored against ticket["priority"] on the test split."""
import json
import re
from collections import Counter

import lantern
from lantern import data

URGENT = re.compile(
    r"burn|injur|hurt|dizz|headache|smoke|fire|flare|carbon monoxide"
    r"|never placed|didn't place|hacked|someone else|locked out"
    r"|fly out|leave on|trip|tomorrow|this weekend|third (time|message)",
    re.IGNORECASE)
LOW_INTENTS = {"product_question", "other"}

test = data.tickets("test")
recs = json.loads(lantern.work("ch69/test_records.json").read_text())


def priority(text, intent):
    if URGENT.search(text):
        return "urgent"
    return "low" if intent in LOW_INTENTS else "normal"


pred = [priority(t["text"], r["intent"]) for t, r in zip(test, recs)]
gold = [t["priority"] for t in test]
print("accuracy", round(sum(p == g for p, g in zip(pred, gold))
                        / len(gold), 3))
for level in ("urgent", "normal", "low"):
    tp = sum(p == g == level for p, g in zip(pred, gold))
    n_pred = pred.count(level)
    n_gold = gold.count(level)
    print(f"{level:7} gold {n_gold:3}  precision {tp / max(n_pred, 1):.3f}"
          f"  recall {tp / max(n_gold, 1):.3f}")
print("confusions:", Counter((g, p) for g, p in zip(gold, pred)
                             if g != p).most_common(4))
