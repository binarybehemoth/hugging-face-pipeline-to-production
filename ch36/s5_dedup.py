import numpy as np
import transformers
from sentence_transformers import SentenceTransformer

from lantern import data, show

transformers.logging.set_verbosity_error()
train, test = data.tickets("train"), data.tickets("test")
flat = [" ".join(r["text"].lower().split()) for r in train]
print("exact duplicates in train:", len(flat) - len(set(flat)))
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2", device="cpu")
E = model.encode([r["text"] for r in train],
                 normalize_embeddings=True)
T = model.encode([r["text"] for r in test],
                 normalize_embeddings=True)
S = E @ E.T
np.fill_diagonal(S, 0)
near, leak = S.max(axis=1), (T @ E.T).max(axis=1)
rows = []
for th in (0.98, 0.95, 0.90, 0.85):
    keep = [0]
    for i in range(1, len(E)):
        if (E[keep] @ E[i]).max() < th:
            keep.append(i)
    rows.append({"cosine >=": th,
                 "train with a twin": int((near >= th).sum()),
                 "kept of 2,000": len(keep),
                 "test with a twin": int((leak >= th).sum())})
show.table(rows, floats=2)
for i in np.argsort(-near)[[0, 200]]:
    j = int(S[i].argmax())
    a, b = train[i], train[j]
    print(f"{S[i, j]:.3f}  {a['label']} / {b['label']}")
    for r in (a, b):
        show.say(show.cut(r["text"], 62), indent="  ")
