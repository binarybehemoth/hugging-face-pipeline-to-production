"""Exercise 4 (answers): a 2-layer DistilBERT student built from the
teacher's embeddings and its layers 0 and 5, then distilled."""
import copy

import torch
import torch.nn.functional as F
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, PrinterCallback, Trainer,
                          TrainingArguments, set_seed)

import lantern
from ch38.router import compute_metrics, ensure_router, ticket_splits

tok = AutoTokenizer.from_pretrained(ensure_router())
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
T, ALPHA = 2.0, 0.5


class DistillTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        t_logits = inputs.pop("teacher_logits", None)
        out = model(**inputs)
        if t_logits is None:
            return (out.loss, out) if return_outputs else out.loss
        kd = F.kl_div(F.log_softmax(out.logits / T, dim=-1),
                      F.softmax(t_logits / T, dim=-1),
                      reduction="batchmean") * T * T
        loss = ALPHA * out.loss + (1 - ALPHA) * kd
        return (loss, out) if return_outputs else loss


set_seed(0)
config = copy.deepcopy(teacher.config)
config.n_layers = 2
student = AutoModelForSequenceClassification.from_config(config)
state = teacher.cpu().state_dict()
pick = {"distilbert.transformer.layer.0.": "distilbert.transformer"
        ".layer.0.", "distilbert.transformer.layer.5.":
        "distilbert.transformer.layer.1."}
copied = {}
for key, value in state.items():
    if ".transformer.layer." not in key:
        copied[key] = value                  # embeddings and head
    for old, new in pick.items():
        if key.startswith(old):
            copied[new + key[len(old):]] = value
missing = student.load_state_dict(copied, strict=False)
print("not copied:", missing.missing_keys, missing.unexpected_keys)
n = sum(p.numel() for p in student.parameters())
args = TrainingArguments(
    output_dir=str(lantern.work("ch55/ex4")), num_train_epochs=5,
    per_device_train_batch_size=32, learning_rate=1e-4,
    warmup_steps=0.1, weight_decay=0.01,
    remove_unused_columns=False, save_strategy="no",
    report_to="none", disable_tqdm=True)
trainer = DistillTrainer(model=student, args=args,
                         train_dataset=train_kd,
                         processing_class=tok,
                         compute_metrics=compute_metrics)
trainer.remove_callback(PrinterCallback)
before = trainer.predict(splits["test"]).metrics
seconds = trainer.train().metrics["train_runtime"]
m = trainer.predict(splits["test"]).metrics
print(f"2-layer DistilBERT from layers 0 and 5: {n / 1e6:.1f}M"
      f" parameters, {4 * n / 1e6:.0f} MB in float32")
print(f"before training acc {before['test_accuracy']:.3f};"
      f" after {seconds:.0f} s: acc {m['test_accuracy']:.3f},"
      f" macro-F1 {m['test_macro_f1']:.3f}")
