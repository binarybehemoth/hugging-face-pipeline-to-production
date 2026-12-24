"""Exercise 1: the lowest threshold that keeps 95% on validation."""
import numpy as np
from transformers import pipeline

from ch38.router import ensure_router
from lantern import data

router = pipeline("text-classification",
                  model=str(ensure_router()))


def scores(split):
    tickets = data.tickets(split)
    out = router([t["text"] for t in tickets], batch_size=64,
                 truncation=True)
    p = np.array([o["score"] for o in out])
    ok = np.array([o["label"] == t["label"]
                   for o, t in zip(out, tickets)])
    return p, ok


p_val, ok_val = scores("validation")
taus = np.round(np.arange(0.30, 1.00, 0.01), 2)
chosen = next(t for t in taus if ok_val[p_val >= t].mean() >= 0.95)
keep = p_val >= chosen
print(f"validation: tau {chosen}, to a person {1 - keep.mean():.1%},"
      f" rest {ok_val[keep].mean():.3f}")
p_test, ok_test = scores("test")
keep = p_test >= chosen
print(f"test:       tau {chosen}, to a person {1 - keep.mean():.1%},"
      f" rest {ok_test[keep].mean():.3f}")
