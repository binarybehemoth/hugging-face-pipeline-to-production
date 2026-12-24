import numpy as np
import torch
from sklearn.metrics import recall_score
from torch.nn.functional import cross_entropy
from transformers import PrinterCallback, Trainer

from ch38.router import LABELS
from common import args, new_model, parts, splits
from lantern import show

counts = np.bincount(splits["train"]["label"], minlength=8)
weights = torch.tensor(counts.sum() / (len(LABELS) * counts),
                       dtype=torch.float32)       # other: 2.84


def weighted_loss(outputs, labels, num_items_in_batch=None):
    w = weights.to(outputs.logits.device)
    return cross_entropy(outputs.logits, labels, weight=w)


class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = weighted_loss(outputs, labels)
        return (loss, outputs) if return_outputs else loss


runs = {"plain loss": (Trainer, {}),
        "subclass": (WeightedTrainer, {}),
        "compute_loss_func":
            (Trainer, {"compute_loss_func": weighted_loss})}
rows = []
for name, (cls, extra) in runs.items():
    trainer = cls(model=new_model(), args=args("loss", epochs=4),
                  **parts, **extra)
    trainer.remove_callback(PrinterCallback)
    trainer.train()
    out = trainer.predict(splits["validation"])
    pred = out.predictions.argmax(-1)
    other = recall_score(out.label_ids, pred, labels=[7],
                         average=None)[0]
    rows.append([name, out.metrics["test_accuracy"],
                 out.metrics["test_macro_f1"], other])
show.table(rows, headers=["loss", "accuracy", "macro-F1",
                          "recall: other"])
