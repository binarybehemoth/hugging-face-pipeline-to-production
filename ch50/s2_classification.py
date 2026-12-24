import json

from sklearn.metrics import accuracy_score, f1_score

import lantern
from ch38.router import predict
from ch50.metrics import report
from lantern import data

gold = [r["label"] for r in data.tickets("test")]
pred = predict([r["text"] for r in data.tickets("test")])
lantern.work("ch50/test_predictions.json").write_text(
    json.dumps(pred))                          # for 50.8 and 50.9
print(f"accuracy {accuracy_score(gold, pred):.4f}")
print(*(f"{avg}-F1 {f1_score(gold, pred, average=avg):.4f}"
        for avg in ("micro", "macro", "weighted")))
rep = report(gold, pred)                       # ch50/metrics.py
for lab in ("shipping", "product_question", "other"):
    c = rep["per_class"][lab]
    print(f"{lab:16} P {c['precision']:.3f}  R {c['recall']:.3f}"
          f"  F1 {c['f1']:.3f}  support {c['support']}")
