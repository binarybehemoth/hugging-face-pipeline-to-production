"""Exercise 4 of Chapter 25: a rule that refuses unanswerable questions."""
import numpy as np
from sentence_transformers import SentenceTransformer

from ch25.index import ensure_index, search
from lantern import data, show

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ids, matrix = ensure_index(MODEL)
model = SentenceTransformer(MODEL)
questions = data.questions()
vectors = model.encode_query([q["question"] for q in questions],
                             normalize_embeddings=True)
ranked = search(vectors, matrix, ids, k=10)
answerable = np.array([bool(q["passage_ids"]) for q in questions])
top1 = np.array([row[0][1] for row in ranked])
gap = np.array([row[0][1] - row[1][1] for row in ranked])
rows = []
for name, values in [("top-1 score", top1), ("gap 1st-2nd", gap),
                     ("score + 2 x gap", top1 + 2 * gap)]:
    # the strictest threshold that still refuses all 8 unanswerable
    cut = values[~answerable].max()
    refused = int((values[answerable] <= cut).sum())
    rows.append({"signal": name, "refuse if <=": float(cut),
                 "answerable refused": f"{refused} of 72"})
show.table(rows, floats=3)
for name, values in [("top-1 score", top1), ("gap", gap)]:
    print(f"{name}: unanswerable mean {values[~answerable].mean():.3f},"
          f" answerable mean {values[answerable].mean():.3f}")
