from collections import Counter

from sklearn.metrics import f1_score

from ch13.baseline import zero_shot_router
from lantern import data, hw

test = data.tickets("test")
texts = [t["text"] for t in test]
gold = [t["label"] for t in test]
zero_shot_router(texts[:2])                 # load the model once
with hw.peak() as p:
    pred = zero_shot_router(texts)
acc = sum(a == b for a, b in zip(pred, gold)) / len(gold)
f1 = f1_score(gold, pred, average="macro")
print(f"accuracy {acc:.3f}, macro-F1 {f1:.3f}")
print(f"{hw.rate(len(gold), p.seconds):.1f} tickets/s; {p}")
errors = Counter((g, q) for q, g in zip(pred, gold) if q != g)
for (g, q), n in errors.most_common(2):
    print(f"{n} {g} tickets routed to {q}")
