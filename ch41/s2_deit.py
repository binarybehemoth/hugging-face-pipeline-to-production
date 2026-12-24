# Companion of s2_train.py, quoted in 41.7:
# DeiT-tiny, batch 32, 3 epochs.
import torch
import transformers
from datasets import load_dataset
from sklearn.metrics import confusion_matrix
from torchvision.transforms import v2
from transformers import (AutoImageProcessor,
                          AutoModelForImageClassification,
                          PrinterCallback, Trainer,
                          TrainingArguments)

import lantern
from lantern import hw

beans = load_dataset("AI-Lab-Makerere/beans")
names = beans["train"].features["labels"].names
mid = "facebook/deit-tiny-patch16-224"
proc = AutoImageProcessor.from_pretrained(mid)
side = proc.size["height"]
finish = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
          v2.Normalize(proc.image_mean, proc.image_std)]
train_tf = v2.Compose([v2.RandomResizedCrop(side, scale=(0.6, 1)),
                       v2.RandomHorizontalFlip(), *finish])
eval_tf = v2.Compose([v2.Resize((side, side)), *finish])

def on_access(tf):                  # runs each time a row is read
    def fn(batch):
        return {"pixel_values": [tf(im.convert("RGB"))
                                 for im in batch["image"]],
                "labels": batch["labels"]}
    return fn

train = beans["train"].with_transform(on_access(train_tf))
val = beans["validation"].with_transform(on_access(eval_tf))
test = beans["test"].with_transform(on_access(eval_tf))
print(len(train), len(val), len(test), "photos;", *names)
print(type(proc).__name__, side, "mean", proc.image_mean)
a, b = (train[0]["pixel_values"] for _ in range(2))
print("row 0 read twice:", tuple(a.shape),
      f"mean {a.mean():.3f}, then {b.mean():.3f}")

def collate(rows):
    return {"pixel_values": torch.stack([r["pixel_values"]
                                         for r in rows]),
            "labels": torch.tensor([r["labels"] for r in rows])}

def accuracy(p):
    return {"accuracy": (p.predictions.argmax(-1)
                         == p.label_ids).mean()}

transformers.set_seed(0)               # before the new head
model = AutoModelForImageClassification.from_pretrained(
    mid, id2label=dict(enumerate(names)),
    label2id={n: i for i, n in enumerate(names)},
    ignore_mismatched_sizes=True)       # 1,000 classes -> 3
print(f"{model.num_parameters() / 1e6:.1f}M parameters")
args = TrainingArguments(
    output_dir=str(lantern.work("ch41/beans-deit")),
    num_train_epochs=3, per_device_train_batch_size=32,
    per_device_eval_batch_size=32, learning_rate=5e-5,
    warmup_steps=0.1, save_strategy="no", report_to="none",
    remove_unused_columns=False, disable_tqdm=True, seed=0)
trainer = Trainer(model=model, args=args, train_dataset=train,
                  data_collator=collate, processing_class=proc,
                  compute_metrics=accuracy)
trainer.remove_callback(PrinterCallback)
before = trainer.evaluate(val)["eval_accuracy"]
with hw.peak() as p:
    out = trainer.train()
after = trainer.evaluate(val)["eval_accuracy"]
print(f"validation {before:.3f} -> {after:.3f}; {out.global_step}"
      f" steps on {model.device}, {model.dtype}")
print(f"{p.seconds:.0f} s, peak {p.gpu_mb:,.0f} MB")
pred = trainer.predict(test)
y, guess = pred.label_ids, pred.predictions.argmax(-1)
print(f"test accuracy {(y == guess).mean():.3f}")
print("confusion, rows = truth:",
      confusion_matrix(y, guess).tolist())
