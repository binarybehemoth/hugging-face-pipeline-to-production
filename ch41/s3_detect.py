from collections import Counter, defaultdict

import numpy as np
import torch
import transformers
from datasets import load_dataset
from torchvision.ops import box_iou
from transformers import (AutoImageProcessor,
                          AutoModelForObjectDetection,
                          PrinterCallback, Trainer,
                          TrainingArguments)

import lantern
from lantern import hw, show

ds = load_dataset("Francesco/chess-pieces-mjzgj")
names = ds["train"].features["objects"]["category"].feature.names
n = [len(o["bbox"]) for o in ds["train"]["objects"]]
print(len(ds["train"]), "photos,", len(names), "classes:",
      names[0], names[1], "...", names[-1])
print(f"boxes per photo: mean {np.mean(n):.1f}, max {max(n)}")

def coco(row):                    # one photo -> COCO annotations
    o = row["objects"]
    return {"image_id": row["image_id"], "annotations": [
        {"bbox": b, "category_id": c, "area": a, "iscrowd": 0}
        for b, c, a in zip(o["bbox"], o["category"], o["area"])]}

mid = "ustc-community/dfine-nano-coco"
proc = AutoImageProcessor.from_pretrained(mid)
row = ds["train"][0]
enc = proc(images=[row["image"]], annotations=[coco(row)],
           return_tensors="pt")
label = enc["labels"][0]                    # one dict per photo
print(type(proc).__name__, tuple(enc["pixel_values"].shape))
print("labels[0]:", *sorted(label))
print("box", row["objects"]["bbox"][0], "->",
      [round(v, 3) for v in label["boxes"][0].tolist()])
transformers.set_seed(1)              # seeds 0 and 2: see text
model = AutoModelForObjectDetection.from_pretrained(
    mid, id2label=dict(enumerate(names)),
    label2id={c: i for i, c in enumerate(names)},
    ignore_mismatched_sizes=True)
out = model(pixel_values=enc["pixel_values"], labels=[label])
print("logits", tuple(out.logits.shape), "boxes",
      tuple(out.pred_boxes.shape), f"loss {out.loss:.1f}")
parts = " ".join(out.loss_dict)
show.say(f"{len(out.loss_dict)} loss parts: {parts}")

def ap50(model, split):
    """Average precision at IoU >= 0.5, mean over classes."""
    model.eval()
    found, total = defaultdict(list), Counter()
    for row in split:
        img = row["image"].convert("RGB")
        x = proc(images=[img], return_tensors="pt")
        with torch.no_grad():
            det = proc.post_process_object_detection(
                model(**x.to(model.device)), threshold=0.01,
                target_sizes=[img.size[::-1]])[0]
        truth = torch.tensor(row["objects"]["bbox"]).view(-1, 4)
        truth[:, 2:] += truth[:, :2]           # -> x0, y0, x1, y1
        cls = torch.tensor(row["objects"]["category"])
        total.update(cls.tolist())
        taken = set()
        for i in det["scores"].argsort(descending=True).tolist():
            c = int(det["labels"][i])
            same = (cls == c).nonzero().flatten().tolist()
            box = det["boxes"][i:i + 1].cpu()
            iou = box_iou(box, truth[same])
            j = same[int(iou.argmax())] if same else None
            hit = (j is not None and j not in taken
                   and iou.max() >= 0.5)
            taken |= {j} if hit else set()
            found[c].append((float(det["scores"][i]), hit))
    aps = []
    for c, n_true in total.items():
        ranked = sorted(found[c], reverse=True)       # by score
        tp = np.cumsum([hit for _, hit in ranked])
        precision = tp / np.arange(1, len(ranked) + 1)
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        recall_steps = np.diff(np.concatenate([[0], tp / n_true]))
        aps.append(float(np.sum(recall_steps * precision)))
    return np.mean(aps)

def on_access(batch):              # decode, resize, convert boxes
    rows = [dict(zip(batch, v)) for v in zip(*batch.values())]
    e = proc(images=[r["image"].convert("RGB") for r in rows],
             annotations=[coco(r) for r in rows],
             return_tensors="pt")
    return {"pixel_values": list(e["pixel_values"]),
            "labels": e["labels"]}

def collate(rows):                  # labels stay a list of dicts
    return {"pixel_values": torch.stack([r["pixel_values"]
                                         for r in rows]),
            "labels": [r["labels"] for r in rows]}

args = TrainingArguments(
    output_dir=str(lantern.work("ch41/dfine-chess")),
    max_steps=300, per_device_train_batch_size=4,
    learning_rate=5e-5, lr_scheduler_type="cosine",
    weight_decay=1e-4, max_grad_norm=0.1, warmup_steps=0.1,
    logging_steps=60, save_strategy="no", report_to="none",
    remove_unused_columns=False, disable_tqdm=True, seed=0)
train = ds["train"].with_transform(on_access)
trainer = Trainer(model=model, args=args, train_dataset=train,
                  data_collator=collate, processing_class=proc)
trainer.remove_callback(PrinterCallback)
before = ap50(model, ds["test"])
with hw.peak() as p:
    trainer.train()
log = trainer.state.log_history
print("loss every 60 steps:",
      [round(h["loss"], 1) for h in log if "loss" in h])
print(f"AP50 on {len(ds['test'])} test photos: {before:.3f} ->"
      f" {ap50(model, ds['test']):.3f}; {p.seconds:.0f} s,"
      f" peak {p.gpu_mb:,.0f} MB")
trainer.save_model()                  # for the figure below
