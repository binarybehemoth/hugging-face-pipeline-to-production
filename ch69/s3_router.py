import numpy as np
from transformers import pipeline

from ch38.router import ensure_router
from lantern import data, show

router = pipeline("text-classification",
                  model=str(ensure_router()))
print("router on", router.device, router.model.dtype)

taus = (0.5, 0.6, 0.7, 0.8, 0.9)
rows = [{"tau": f"{tau:.1f}"} for tau in taus]
for split, short in (("validation", "val"), ("test", "test")):
    tickets = data.tickets(split)
    out = router([t["text"] for t in tickets], batch_size=64,
                 truncation=True)
    p = np.array([o["score"] for o in out])     # top probability
    ok = np.array([o["label"] == t["label"]
                   for o, t in zip(out, tickets)])
    print(f"{split}: {len(ok)} tickets, accuracy {ok.mean():.3f}")
    for row, tau in zip(rows, taus):
        keep = p >= tau                          # answered alone
        row[f"{short} to person"] = f"{1 - keep.mean():.1%}"
        row[f"{short} rest"] = ok[keep].mean()
show.table(rows, align="lrrrr")
