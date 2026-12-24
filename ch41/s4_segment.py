import hashlib

import numpy as np
import torch
import transformers
from datasets import load_dataset
from transformers import (AutoImageProcessor,
                          AutoModelForSemanticSegmentation)

from lantern import hw

ds = load_dataset("nateraw/ade20k-tiny")
md5 = lambda row: hashlib.md5(row["image"].tobytes()).hexdigest()
same = sum(md5(a) == md5(b)
           for a, b in zip(ds["train"], ds["validation"]))
print(f"validation photos that repeat train: {same} of"
      f" {len(ds['validation'])}")
rows = list(ds["train"])
train_rows, held_out = rows[:7], rows[7:]     # hold out 3 photos
mid = "nvidia/segformer-b0-finetuned-ade-512-512"
proc = AutoImageProcessor.from_pretrained(mid)
dev = hw.device()

def mean_iou(model, rows, to_ids, classes=None):
    model.eval()
    scores = []
    for r in rows:
        x = proc(images=r["image"].convert("RGB"),
                 return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model(**x)
        pred = proc.post_process_semantic_segmentation(
            out, target_sizes=[r["image"].size[::-1]])[0]
        pred, truth = pred.cpu().numpy(), to_ids(r["label"])
        keep = truth != 255                   # 255 = ignore
        pred, truth = pred[keep], truth[keep]
        ious = [((pred == c) & (truth == c)).sum()
                / ((pred == c) | (truth == c)).sum()
                for c in (classes or np.unique(truth))
                if ((pred == c) | (truth == c)).any()]
        scores.append(np.mean(ious))
    return np.mean(scores)

Seg = AutoModelForSemanticSegmentation
base = Seg.from_pretrained(mid).to(dev)
ade = lambda m: (np.array(m, dtype=np.int64) - 1) % 256  # 0:255
print("do_reduce_labels", proc.do_reduce_labels, "| ignore index",
      base.config.semantic_loss_ignore_index)
print(f"150-class model on the 3 held-out photos: mean IoU"
      f" {mean_iou(base, held_out, ade):.3f}")

pixels = sum(np.bincount(np.array(r["label"]).ravel(),
                         minlength=256) for r in train_rows)
pixels[0] = 0                                 # ADE20K's "other"
top = np.argsort(pixels)[::-1][:5]
names = [base.config.id2label[int(k) - 1] for k in top]
lut = np.full(256, 255, dtype=np.uint8)       # other classes: 255
lut[top] = np.arange(5)
remap = lambda m: lut[np.array(m)]
transformers.set_seed(0)                    # before the new head
model = Seg.from_pretrained(
    mid, id2label=dict(enumerate(names)),
    label2id={c: i for i, c in enumerate(names)},
    ignore_mismatched_sizes=True).to(dev)
first = mean_iou(model, held_out, remap, range(5))
opt = torch.optim.AdamW(model.parameters(), lr=6e-5)
model.train()
with hw.peak() as p:
    for step in range(80):                  # batches of 2 photos
        pair = [train_rows[(2 * step + k) % 7] for k in (0, 1)]
        enc = proc(images=[r["image"] for r in pair],
                   segmentation_maps=[remap(r["label"])
                                      for r in pair],
                   return_tensors="pt").to(dev)
        loss = model(**enc).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
print("new classes:", *names)
print(*[f"{k} {tuple(v.shape)}" for k, v in enc.items()])
held = mean_iou(model, held_out, remap, range(5))
seen = mean_iou(model, train_rows, remap, range(5))
print(f"held-out mean IoU {first:.3f} -> {held:.3f};"
      f" training photos {seen:.3f}")
print(f"80 steps: last loss {loss:.2f}, {p.seconds:.0f} s on"
      f" {dev}, peak {p.gpu_mb:,.0f} MB")
