import numpy as np
from transformers import pipeline

from ch38.router import ensure_router
from lantern import data, show

train = data.tickets("train")                  # 2,000 tickets
clf = pipeline("text-classification", model=str(ensure_router()),
               top_k=None)                     # all 8 scores
out = clf([r["text"] for r in train], batch_size=64,
          truncation=True)
p_given = np.array([next(s["score"] for s in o
                         if s["label"] == r["label"])
                    for o, r in zip(out, train)])
order = np.argsort(p_given)                    # least likely 1st
noisy = np.array([r["noisy"] for r in train])  # the 40 planted
print("planted wrong labels among the 40 least likely:",
      noisy[order[:40]].sum(), "| among 80:",
      noisy[order[:80]].sum())
i = order[0]
show.say(f"{train[i]['id']} labeled {train[i]['label']}, p ="
         f" {p_given[i]:.3f}, model {out[i][0]['label']},"
         f" noisy {noisy[i]}: {train[i]['text']}")
