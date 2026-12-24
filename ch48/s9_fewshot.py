import random
import time

import numpy as np
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from setfit import SetFitModel, Trainer, TrainingArguments
from sklearn.linear_model import LogisticRegression
from transformers import ProgressCallback

import lantern
from lantern import data, show

LABELS = list(data.LABELS)
train, test = data.tickets("train"), data.tickets("test")
y_test = np.array([LABELS.index(t["label"]) for t in test])


def shots(k, seed):
    """k correctly labeled training tickets per intent."""
    rng = random.Random(seed)
    clean = [r for r in train if not r["noisy"]]
    return [t for label in LABELS for t in rng.sample(
        [r for r in clean if r["label"] == label], k)]


rows = []
for model_id in ("sentence-transformers/all-MiniLM-L6-v2",
                 "BAAI/bge-small-en-v1.5"):
    model = SentenceTransformer(model_id)
    x_test = model.encode([t["text"] for t in test])
    for k in (8, 32):
        acc = []
        for seed in (0, 1, 2):
            few = shots(k, seed)
            x = model.encode([t["text"] for t in few])
            y = [LABELS.index(t["label"]) for t in few]
            clf = LogisticRegression(max_iter=2000).fit(x, y)
            acc.append((clf.predict(x_test) == y_test).mean())
        rows.append({"method": model_id.split("/")[1] + " + LR",
                     "per class": k, "accuracy": np.mean(acc),
                     "spread": np.std(acc)})

seconds = []
for k in (8, 32):
    few = Dataset.from_list([{"text": t["text"],
                              "label": LABELS.index(t["label"])}
                             for t in shots(k, 0)])
    model = SetFitModel.from_pretrained(
        "sentence-transformers/all-MiniLM-L6-v2")
    args = TrainingArguments(
        output_dir=str(lantern.work("ch48/setfit")),
        batch_size=32, num_epochs=1, num_iterations=5, seed=0,
        save_strategy="no", logging_strategy="no",
        report_to="none")
    start = time.perf_counter()
    trainer = Trainer(model=model, args=args, train_dataset=few)
    trainer.remove_callback(ProgressCallback)    # no log lines
    trainer.train()
    seconds.append(time.perf_counter() - start)
    pred = model.predict([t["text"] for t in test], as_numpy=True)
    acc = (pred == y_test).mean()
    rows.append({"method": "SetFit, all-MiniLM-L6-v2",
                 "per class": k, "accuracy": acc, "spread": 0.0})
show.table(rows)
print("SetFit training on {}: {:.0f} s and {:.0f} s".format(
    model.device, *seconds))
