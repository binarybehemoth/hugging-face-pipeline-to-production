from datasets import Dataset
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, PrinterCallback, Trainer,
                          TrainingArguments, set_seed)

import lantern
from lantern import data, hw

base = "distilbert/distilbert-base-uncased"
labels = list(data.LABELS)
label2id = {name: i for i, name in enumerate(labels)}
tok = AutoTokenizer.from_pretrained(base)

def tickets(split):
    rows = data.tickets(split)
    ds = Dataset.from_dict({
        "text": [r["text"] for r in rows],
        "label": [label2id[r["label"]] for r in rows]})
    return ds.map(lambda b: tok(b["text"], truncation=True,
                                max_length=128),
                  batched=True, remove_columns=["text"])

train, val, test = (tickets(s) for s in ("train", "validation",
                                          "test"))
print("rows:", len(train), len(val), len(test))
print("columns:", ", ".join(train.column_names))
set_seed(0)
model = AutoModelForSequenceClassification.from_pretrained(
    base, num_labels=len(labels),
    id2label=dict(enumerate(labels)), label2id=label2id)

def accuracy(eval_pred):
    logits, y = eval_pred
    return {"accuracy": float((logits.argmax(-1) == y).mean())}

args = TrainingArguments(
    output_dir=str(lantern.work("ch05/checkpoints")),
    num_train_epochs=3, per_device_train_batch_size=32,
    per_device_eval_batch_size=64, learning_rate=5e-5,
    warmup_steps=0.1, weight_decay=0.01, eval_strategy="epoch",
    save_strategy="no", logging_strategy="epoch",
    report_to="none", seed=0, disable_tqdm=True)
trainer = Trainer(model=model, args=args, train_dataset=train,
                  eval_dataset=val, processing_class=tok,
                  compute_metrics=accuracy)
trainer.remove_callback(PrinterCallback)
with hw.peak() as p:
    trainer.train()
print(f"{trainer.state.global_step} steps on {model.device}:"
      f" {p.seconds:.0f} s, peak GPU {p.gpu_mb:,.0f} MB")
for h in trainer.state.log_history:
    if "eval_accuracy" in h:
        print(f"epoch {h['epoch']:.0f}",
              f" eval loss {h['eval_loss']:.3f}",
              f" accuracy {h['eval_accuracy']:.3f}")
pred = trainer.predict(test)
hits = pred.predictions.argmax(-1) == pred.label_ids
print(f"test accuracy {hits.mean():.3f} (600 tickets),"
      f" {hits[:200].mean():.3f} (first 200)")
trainer.save_model(str(lantern.work("ch05/router")))
