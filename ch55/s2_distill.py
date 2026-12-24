import torch
import torch.nn.functional as F
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, PrinterCallback, Trainer,
                          TrainingArguments, set_seed)

import lantern
from ch38.router import (LABELS, compute_metrics, ensure_router,
                         ticket_splits)
from ch50.metrics import mcnemar
from lantern import show

STUDENT = "google/bert_uncased_L-2_H-128_A-2"
tok = AutoTokenizer.from_pretrained(STUDENT)
splits = ticket_splits(tok)          # one tokenization for both
teacher = AutoModelForSequenceClassification.from_pretrained(
    ensure_router(), device_map="auto").eval()


@torch.no_grad()
def teacher_logits(ds):
    """The teacher's raw scores for every row, in row order."""
    cols = ds.select_columns(["input_ids", "attention_mask"])
    out = []
    for rows in cols.iter(batch_size=128):
        enc = tok.pad(rows, return_tensors="pt")
        out += teacher(**enc.to(teacher.device)).logits.tolist()
    return out


train_kd = splits["train"].add_column(
    "teacher_logits", teacher_logits(splits["train"]))
same = tok.get_vocab() == AutoTokenizer.from_pretrained(
    ensure_router()).get_vocab()
print("same vocabulary as the teacher:", same)
T, ALPHA = 2.0, 0.5


class DistillTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        t_logits = inputs.pop("teacher_logits", None)
        out = model(**inputs)                # loss = CE on labels
        if t_logits is None:                 # evaluation sets
            return (out.loss, out) if return_outputs else out.loss
        kd = F.kl_div(F.log_softmax(out.logits / T, dim=-1),
                      F.softmax(t_logits / T, dim=-1),
                      reduction="batchmean") * T * T
        loss = ALPHA * out.loss + (1 - ALPHA) * kd
        return (loss, out) if return_outputs else loss


def train_student(trainer_class, train_set, name):
    set_seed(0)                              # before the new head
    model = AutoModelForSequenceClassification.from_pretrained(
        STUDENT, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={n: i for i, n in enumerate(LABELS)})
    args = TrainingArguments(
        output_dir=str(lantern.work(f"ch55/{name}")),
        num_train_epochs=10, per_device_train_batch_size=32,
        learning_rate=3e-4, warmup_steps=0.1, weight_decay=0.01,
        remove_unused_columns=False,         # keep teacher_logits
        save_strategy="no", report_to="none", disable_tqdm=True)
    trainer = trainer_class(model=model, args=args,
                            train_dataset=train_set,
                            processing_class=tok,
                            compute_metrics=compute_metrics)
    trainer.remove_callback(PrinterCallback)
    seconds = trainer.train().metrics["train_runtime"]
    trainer.save_model()                     # into output_dir
    return trainer.model, trainer.predict(splits["test"]), seconds


def row(name, model, folder, seconds, acc, f1):
    size = (folder / "model.safetensors").stat().st_size
    n = sum(p.numel() for p in model.parameters())
    return {"model": name, "params": show.num(n),
            "MB": f"{size / 1e6:.1f}", "train": seconds,
            "acc": acc, "macro-F1": f1}


gold = splits["test"]["label"]
t = compute_metrics((teacher_logits(splits["test"]), gold))
rows = [row("teacher", teacher, ensure_router(), "-",
            t["accuracy"], t["macro_f1"])]
preds = {}
for name, cls, data in [("student-ce", Trainer, splits["train"]),
                        ("student-kd", DistillTrainer, train_kd)]:
    model, result, seconds = train_student(cls, data, name)
    preds[name] = result.predictions.argmax(-1)
    m = result.metrics
    rows.append(row(name, model, lantern.work(f"ch55/{name}"),
                    f"{seconds:.1f} s", m["test_accuracy"],
                    m["test_macro_f1"]))
show.table(rows)
test = mcnemar(gold, preds["student-kd"], preds["student-ce"])
print(f"only kd right: {test['a_only']}, only ce right:"
      f" {test['b_only']}, McNemar p = {test['p']:.2f}")
