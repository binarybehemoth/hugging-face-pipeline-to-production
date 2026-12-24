import random

from datasets import Dataset
from transformers import (AutoModelForMultipleChoice,
                          AutoTokenizer,
                          DataCollatorForMultipleChoice,
                          PrinterCallback, Trainer,
                          TrainingArguments, set_seed)

import lantern
from lantern import data, hw

name = "distilbert/distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(name)
intents = list(data.LABELS)
rnd = random.Random(0)


def choices_for(split, k):
    """Each ticket with k intent definitions, one right."""
    rows = []
    for t in data.tickets(split):
        wrong = [i for i in intents if i != t["label"]]
        options = [t["label"]] + rnd.sample(wrong, k - 1)
        rnd.shuffle(options)
        enc = tok([t["text"]] * k,
                  [data.LABEL_RULES[o] for o in options],
                  truncation=True, max_length=128)
        rows.append({"input_ids": enc["input_ids"],
                     "attention_mask": enc["attention_mask"],
                     "label": options.index(t["label"])})
    return Dataset.from_list(rows)


train = choices_for("train", 4)
test4, test8 = choices_for("test", 4), choices_for("test", 8)
collate = DataCollatorForMultipleChoice(tok)
batch = collate([train[i] for i in range(8)])
print({k: tuple(v.shape) for k, v in batch.items()})
set_seed(0)
model = AutoModelForMultipleChoice.from_pretrained(name)
args = TrainingArguments(
    lantern.work("ch40/choice"), num_train_epochs=1,
    per_device_train_batch_size=8, per_device_eval_batch_size=16,
    warmup_steps=0.1, save_strategy="no", report_to="none",
    disable_tqdm=True, seed=0)
trainer = Trainer(
    model=model, args=args, train_dataset=train,
    processing_class=tok, data_collator=collate,
    compute_metrics=lambda p: {"accuracy": float(
        (p.predictions.argmax(-1) == p.label_ids).mean())})
trainer.remove_callback(PrinterCallback)
acc = lambda ds: trainer.evaluate(ds)["eval_accuracy"]
print(f"before: 8 choices {acc(test8):.3f}")
with hw.peak() as p:
    trainer.train()
print(f"{trainer.state.global_step} steps: {p.seconds:.0f} s,"
      f" peak GPU {p.gpu_mb:,.0f} MB")
print(f"after:  4 choices {acc(test4):.3f},"
      f" 8 choices {acc(test8):.3f}")
