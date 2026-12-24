"""Figure for 41.3: the fine-tuned D-FINE nano (saved by s3_detect.py)
on one test photo of the chess set; boxes with a score >= 0.5."""
import torch
from datasets import load_dataset
from PIL import ImageDraw, ImageFont
from transformers import AutoImageProcessor, AutoModelForObjectDetection

import lantern
from lantern import plots

INDEX = 7                                  # the test photo shown
folder = lantern.work("ch41/dfine-chess")
proc = AutoImageProcessor.from_pretrained(folder)
model = AutoModelForObjectDetection.from_pretrained(folder).eval()
names = model.config.id2label
row = load_dataset("Francesco/chess-pieces-mjzgj", split="test")[INDEX]
img = row["image"].convert("RGB")
with torch.no_grad():
    out = model(**proc(images=[img], return_tensors="pt"))
det = proc.post_process_object_detection(
    out, threshold=0.5, target_sizes=[img.size[::-1]])[0]
gray = img.convert("L").convert("RGB")     # the paperback is gray
draw = ImageDraw.Draw(gray)
font = ImageFont.load_default(size=34)
boxes = [b.tolist() for b in det["boxes"]]
for x0, y0, x1, y1 in boxes:
    draw.rectangle((x0, y0, x1, y1), outline=(255, 255, 255), width=5)
    draw.rectangle((x0, y0, x1, y1), outline=(0, 0, 0), width=2)
placed = []                                # label boxes drawn so far

def free(r):
    return all(r[2] < q[0] or r[0] > q[2] or r[3] < q[1] or r[1] > q[3]
               for q in placed)

for score, label, (x0, y0, x1, y1) in zip(det["scores"],
                                          det["labels"], boxes):
    name = names[int(label)].replace("black-", "b-")
    text = f"{name.replace('white-', 'w-')} {score:.2f}"
    w = draw.textlength(text, font=font)
    for tx, ty in ((x0, y0 - 38), (x0, y1 + 2), (x1 + 4, y0),
                   (x0 - w - 4, y0)):
        tx = min(max(0, tx), gray.width - w - 4)
        ty = min(max(0, ty), gray.height - 36)
        r = (tx - 2, ty, tx + w + 2, ty + 36)
        if free(r):
            break
    placed.append(r)
    draw.rectangle(r, fill=(255, 255, 255), outline=(0, 0, 0))
    draw.text((tx, ty), text, fill=(0, 0, 0), font=font)
truth = [names[c] for c in row["objects"]["category"]]
print(len(det["scores"]), "boxes >= 0.5;", len(truth), "true pieces")
print(sorted(names[int(l)] for l in det["labels"]))
print(sorted(truth))
plots.save_image(gray, 41, "detections")
