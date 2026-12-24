import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, PrinterCallback, Trainer,
                          TrainingArguments, set_seed)

import lantern
from lantern import hw, show

name = "distilbert/distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(name)
mrpc = load_dataset("nyu-mll/glue", "mrpc")
pairs = mrpc.map(lambda b: tok(b["sentence1"], b["sentence2"],
                               truncation=True, max_length=128),
                 batched=True,
                 remove_columns=["sentence1", "sentence2", "idx"])
print({split: len(rows) for split, rows in pairs.items()})
first = tok.decode(pairs["train"][0]["input_ids"])
show.say(show.cut(first, 120))
set_seed(0)
model = AutoModelForSequenceClassification.from_pretrained(
    name, num_labels=2)


def metrics(p):
    pred = p.predictions.argmax(-1)
    return {"accuracy": accuracy_score(p.label_ids, pred),
            "f1": f1_score(p.label_ids, pred)}


args = TrainingArguments(
    lantern.work("ch40/mrpc"), num_train_epochs=2,
    per_device_train_batch_size=32, per_device_eval_batch_size=64,
    save_strategy="no", report_to="none", disable_tqdm=True,
    seed=0)
trainer = Trainer(model=model, args=args,
                  train_dataset=pairs["train"],
                  eval_dataset=pairs["validation"],
                  processing_class=tok, compute_metrics=metrics)
trainer.remove_callback(PrinterCallback)
with hw.peak() as p:
    trainer.train()
m = trainer.evaluate()
majority = np.mean(list(mrpc["validation"]["label"]))
print(f"{trainer.state.global_step} steps: {p.seconds:.0f} s,"
      f" peak GPU {p.gpu_mb:,.0f} MB")
print(f"validation accuracy {m['eval_accuracy']:.3f},"
      f" F1 {m['eval_f1']:.3f}; paraphrase share {majority:.3f}")
