import json

import numpy as np

import lantern
from ch50.metrics import bootstrap_ci, report
from lantern import data, show

test = data.tickets("test")
path = lantern.work("ch69/test_records.json")
recs = json.loads(path.read_text())
gold = np.array([t["label"] for t in test])
pred = np.array([r["intent"] for r in recs])
alone = np.array([not r["needs_person"] for r in recs])

def all_right(t, r):           # intent, every id, the product
    ids = [t["order_id"]] if t["order_id"] else []
    return (r["intent"] == t["label"] and r["orders"] == ids
            and t["product"] in r["products"] + [None])
whole = np.array([all_right(t, r) for t, r in zip(test, recs)])

res = {"accuracy": bootstrap_ci(gold, pred),
       "macro_f1": bootstrap_ci(gold, pred, metric="macro_f1"),
       "whole_ticket": bootstrap_ci(whole, np.ones_like(whole)),
       "rest_accuracy": bootstrap_ci(gold[alone], pred[alone])}
for name, ci in res.items():
    print(f"{name:14} {ci['value']:.3f}  (95% CI {ci['low']:.3f}"
          f" to {ci['high']:.3f})")
other = report(gold, pred)["per_class"]["other"]
wrong = gold != pred
print(f"F1 of other {other['f1']:.3f}; {wrong.sum()} errors,"
      f" {(wrong & alone).sum()} of them routed alone")
res["other_f1"] = other["f1"]
lantern.work("ch69/results.json").write_text(json.dumps(res))
i = max(np.flatnonzero(wrong & alone), key=lambda i: recs[i]["p"])
show.say(f"surest error: {gold[i]} -> {pred[i]}"
         f" ({recs[i]['p']:.2f}) {test[i]['text']!r}")
