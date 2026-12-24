import transformers
from datasets import load_dataset
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, Trainer,
                          TrainingArguments)

from lantern import data, work

name = "distilbert/distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(name)
labels = list(data.LABELS)


def encode(batch):
    enc = tok(batch["text"], truncation=True, max_length=128)
    enc["labels"] = [labels.index(x) for x in batch["label"]]
    return enc


transformers.set_seed(0)
model = AutoModelForSequenceClassification.from_pretrained(
    name, num_labels=len(labels))
path = str(data.path("tickets/train.jsonl"))
stream = (load_dataset("json", data_files=path, split="train",
                       streaming=True)
          .shuffle(seed=0, buffer_size=500)
          .map(encode, batched=True)
          .select_columns(["input_ids", "attention_mask",
                           "labels"]))
args = TrainingArguments(
    output_dir=str(work("ch33/stream-run")), max_steps=200,
    per_device_train_batch_size=16, logging_steps=40,
    save_strategy="no", report_to="none", disable_tqdm=True)
trainer = Trainer(model=model, args=args, train_dataset=stream,
                  processing_class=tok)
trainer.remove_callback(transformers.PrinterCallback)
secs = trainer.train().metrics["train_runtime"]
print(model.device, model.dtype, f"{secs:.0f} s")
for log in trainer.state.log_history[:-1]:
    print(f"step {log['step']:3}  epoch {log['epoch']:.2f}"
          f"  loss {log['loss']:.3f}")
