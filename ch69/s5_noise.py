import shutil

import numpy as np
from transformers import pipeline

import lantern
from ch38.router import ensure_router, predict, ticket_splits
from ch38.router import train_router
from ch50.metrics import bootstrap_ci, mcnemar
from lantern import data, hw

train = data.tickets("train")
clf = pipeline("text-classification", model=str(ensure_router()),
               top_k=None)
out = clf([t["text"] for t in train], batch_size=64,
          truncation=True)
p_given = [next(s["score"] for s in o if s["label"] == t["label"])
           for o, t in zip(out, train)]
doubt = set(np.argsort(p_given)[:40].tolist())  # least likely
print("planted wrong labels among the 40 least likely:",
      sum(train[i]["noisy"] for i in doubt))
del clf, out
hw.free()

keep = [t for i, t in enumerate(train) if i not in doubt]
folder = lantern.work("ch69/router-cleaned")
with hw.peak() as pk:                    # Chapter 38's settings
    trainer = train_router(folder, rows=keep)
print(f"retrained on {len(keep):,} tickets in {pk.seconds:.0f} s,"
      f" peak {pk.gpu_mb:,.0f} MB")
for checkpoint in folder.glob("checkpoint-*"):
    shutil.rmtree(checkpoint)            # 800 MB each

test = data.tickets("test")
gold = [t["label"] for t in test]
splits = ticket_splits(trainer.processing_class)
logits = trainer.predict(splits["test"]).predictions
cleaned = [trainer.model.config.id2label[int(i)]
           for i in logits.argmax(-1)]
original = predict([t["text"] for t in test])
for name, pred in (("original", original), ("cleaned", cleaned)):
    acc = bootstrap_ci(gold, pred)
    f1 = bootstrap_ci(gold, pred, metric="macro_f1")["value"]
    print(f"{name:8} accuracy {acc['value']:.4f}"
          f" ({acc['low']:.3f} to {acc['high']:.3f}),"
          f" macro-F1 {f1:.4f}")
m = mcnemar(gold, original, cleaned)
print(f"only original right {m['a_only']}, only cleaned right"
      f" {m['b_only']}, McNemar p = {m['p']:.3f}")
