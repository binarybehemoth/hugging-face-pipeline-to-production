"""Exercise 1 (answers): the distilled student at T = 1, 2 and 4,
and with only the first 200 labels plus the teacher on all 2,000."""
import torch
import torch.nn.functional as F
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, PrinterCallback, Trainer,
                          TrainingArguments, set_seed)

import lantern
from ch38.router import (LABELS, compute_metrics, ensure_router,
                         ticket_splits)

STUDENT = "google/bert_uncased_L-2_H-128_A-2"
tok = AutoTokenizer.from_pretrained(STUDENT)
splits = ticket_splits(tok)
teacher = AutoModelForSequenceClassification.from_pretrained(
    ensure_router(), device_map="auto").eval()


@torch.no_grad()
def teacher_logits(ds):
    cols = ds.select_columns(["input_ids", "attention_mask"])
    out = []
    for rows in cols.iter(batch_size=128):
        enc = tok.pad(rows, return_tensors="pt")
        out += teacher(**enc.to(teacher.device)).logits.tolist()
    return out


train_kd = splits["train"].add_column(
    "teacher_logits", teacher_logits(splits["train"]))


class DistillTrainer(Trainer):
    T, ALPHA = 2.0, 0.5

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        t_logits = inputs.pop("teacher_logits", None)
        has_label = inputs.pop("has_label", None)
        out = model(**inputs)
        if t_logits is None:
            return (out.loss, out) if return_outputs else out.loss
        T = self.T
        kd = F.kl_div(F.log_softmax(out.logits / T, dim=-1),
                      F.softmax(t_logits / T, dim=-1),
                      reduction="batchmean") * T * T
        if has_label is None:
            ce = out.loss
        else:                      # cross-entropy on labeled rows only
            per = F.cross_entropy(out.logits, inputs["labels"],
                                  reduction="none")
            mask = has_label.float()
            ce = (per * mask).sum() / mask.sum().clamp(min=1)
        loss = self.ALPHA * ce + (1 - self.ALPHA) * kd
        return (loss, out) if return_outputs else loss


def train(cls, data, name, T=2.0):
    set_seed(0)
    model = AutoModelForSequenceClassification.from_pretrained(
        STUDENT, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={n: i for i, n in enumerate(LABELS)})
    args = TrainingArguments(
        output_dir=str(lantern.work(f"ch55/ex1-{name}")),
        num_train_epochs=10, per_device_train_batch_size=32,
        learning_rate=3e-4, warmup_steps=0.1, weight_decay=0.01,
        remove_unused_columns=False, save_strategy="no",
        report_to="none", disable_tqdm=True)
    trainer = cls(model=model, args=args, train_dataset=data,
                  processing_class=tok,
                  compute_metrics=compute_metrics)
    if cls is DistillTrainer:
        trainer.T = T
    trainer.remove_callback(PrinterCallback)
    trainer.train()
    m = trainer.predict(splits["test"]).metrics
    print(f"{name:28s} acc {m['test_accuracy']:.3f}"
          f"  macro-F1 {m['test_macro_f1']:.3f}")


for T in (1.0, 2.0, 4.0):
    train(DistillTrainer, train_kd, f"distilled T={T:g}", T)

# scarce labels: 200 labeled tickets; the teacher scores all 2,000
train(Trainer, splits["train"].select(range(200)), "labels only, 200")
flags = [i < 200 for i in range(len(train_kd))]
train(DistillTrainer, train_kd.add_column("has_label", flags),
      "200 labels + teacher on 2,000")
