"""Exercise 3: does the handbook retriever route tickets better?"""
import random

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from ch48.retriever import BASE, ensure_retriever
from lantern import data

LABELS = list(data.LABELS)
train, test = data.tickets("train"), data.tickets("test")
y_test = np.array([LABELS.index(t["label"]) for t in test])
clean = [r for r in train if not r["noisy"]]


def shots(k, seed):
    rng = random.Random(seed)
    return [t for label in LABELS for t in rng.sample(
        [r for r in clean if r["label"] == label], k)]


for name in (BASE, str(ensure_retriever())):
    model = SentenceTransformer(name)
    x_test = model.encode([t["text"] for t in test])
    for k in (8, 32):
        acc = []
        for seed in (0, 1, 2):
            few = shots(k, seed)
            clf = LogisticRegression(max_iter=2000).fit(
                model.encode([t["text"] for t in few]),
                [LABELS.index(t["label"]) for t in few])
            acc.append((clf.predict(x_test) == y_test).mean())
        label = "tuned" if name != BASE else "bge-small"
        print(f"{label:9} {k:2}/class: accuracy {np.mean(acc):.3f}"
              f" (+-{np.std(acc):.3f})")
