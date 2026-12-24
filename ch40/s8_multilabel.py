import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import f1_score, precision_score
from sklearn.metrics import recall_score
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, PrinterCallback, Trainer,
                          TrainingArguments, set_seed)

import lantern
from lantern import data, show

name = "distilbert/distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(name)


def tagged(split):
    rows = [{"text": t["text"],
             "labels": [float(t["order_id"] is not None),
                        float(t["product"] is not None),
                        float(t["priority"] == "urgent")]}
            for t in data.tickets(split)]
    return Dataset.from_list(rows).map(
        lambda b: tok(b["text"], truncation=True, max_length=128),
        batched=True, remove_columns=["text"])


train, val, test = (tagged(s)
                    for s in ("train", "validation", "test"))
y = np.array(train["labels"])
pos_weight = torch.tensor((len(y) - y.sum(0)) / y.sum(0),
                          dtype=torch.float32)
print("positives", y.sum(0).astype(int).tolist(), "of", len(y),
      "| pos_weight", [round(w, 2) for w in pos_weight.tolist()])


def weighted_bce(outputs, labels, num_items_in_batch=None):
    weight = pos_weight.to(labels.device)
    return torch.nn.functional.binary_cross_entropy_with_logits(
        outputs.logits, labels, pos_weight=weight)


def fit(loss=None):
    set_seed(0)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=3,
        problem_type="multi_label_classification")
    args = TrainingArguments(
        lantern.work("ch40/multilabel"), num_train_epochs=2,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64, save_strategy="no",
        report_to="none", disable_tqdm=True, seed=0)
    trainer = Trainer(model=model, args=args, train_dataset=train,
                      processing_class=tok,
                      compute_loss_func=loss)   # None: built-in
    trainer.remove_callback(PrinterCallback)
    trainer.train()
    return trainer


def probs(trainer, ds):
    logits = trainer.predict(ds).predictions
    return torch.sigmoid(torch.tensor(logits)).numpy()


plain, weighted = fit(), fit(weighted_bce)
yv, yt = np.array(val["labels"]), np.array(test["labels"])
pv = probs(plain, val)[:, 2]
best = max(np.arange(0.05, 0.95, 0.05),
           key=lambda t: f1_score(yv[:, 2], pv > t))
rows = []
ways = [("plain, 0.5", plain, 0.5),
        (f"plain, urgent {best:.2f}", plain, best),
        ("pos_weight, 0.5", weighted, 0.5)]
for way, trainer, cut in ways:
    pred = (probs(trainer, test) > [0.5, 0.5, cut]).astype(int)
    rows.append([way, f1_score(yt, pred, average="micro"),
                 *f1_score(yt, pred, average=None),
                 precision_score(yt[:, 2], pred[:, 2],
                                 zero_division=0),
                 recall_score(yt[:, 2], pred[:, 2])])
show.table(rows, headers=["way", "micro", "order", "product",
                          "urgent", "P urg", "R urg"])

model = plain.model
enc = tok(["where is LL-48213?"], return_tensors="pt")
try:
    model(**enc.to(model.device),
          labels=torch.tensor([[1, 0, 1]], device=model.device))
except RuntimeError as e:
    print("integer labels ->", type(e).__name__)
    print(" ", str(e).splitlines()[0][:64])
