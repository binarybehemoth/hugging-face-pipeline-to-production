from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, PrinterCallback, Trainer,
                          TrainingArguments)

import lantern
from ch38.router import (LABELS, compute_metrics, ensure_router,
                         ticket_splits)
from lantern import data, show

path = ensure_router()
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path)
splits = ticket_splits(tok)
args = TrainingArguments(
    output_dir=str(lantern.work("ch38/eval")),
    per_device_eval_batch_size=64, report_to="none",
    disable_tqdm=True)
trainer = Trainer(model=model, args=args, processing_class=tok,
                  compute_metrics=compute_metrics)
trainer.remove_callback(PrinterCallback)
val = trainer.evaluate(splits["validation"])
show.say(str({k: round(v, 3) for k, v in val.items()
              if "_per_" not in k}))
out = trainer.predict(splits["test"])
print(type(out).__name__, out.predictions.shape,
      out.predictions.dtype, sorted(out.metrics)[:2])

pred = out.predictions.argmax(-1)
ours = f1_score(out.label_ids, pred, average=None)
base = data.stats()["tickets"]["baselines"]["tfidf_logreg"]["f1"]
show.say("F1, fine-tuned (TF-IDF): " + ", ".join(
    f"{name} {ours[i]:.2f} ({base[name]:.2f})"
    for i, name in enumerate(LABELS)))
tickets = data.tickets("test")
wrong = [i for i, p in enumerate(pred) if p != out.label_ids[i]]
print(f"test accuracy {out.metrics['test_accuracy']:.3f},"
      f" {len(wrong)} of {len(pred)} wrong, such as:")
for i in wrong[:2]:
    truth, guess = LABELS[out.label_ids[i]], LABELS[pred[i]]
    show.say(f"[{truth} -> {guess}] {tickets[i]['text']}")
