import inspect

import torch
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModelForObjectDetection

import lantern
from lantern import data

repo = "ustc-community/dfine-nano-coco"
proc = AutoImageProcessor.from_pretrained(repo)
model = AutoModelForObjectDetection.from_pretrained(
    repo, dtype=torch.float32)
print(type(proc).__name__, inspect.signature(
    proc.post_process_object_detection))
photo = Image.open(data.photos()[15]["path"]).convert("RGB")
inputs = proc(photo, return_tensors="pt")
print("model input", tuple(inputs["pixel_values"].shape))
with torch.no_grad():
    out = model(**inputs)
w, h = photo.size
for label, sizes in (("with", [(h, w)]), ("without", None)):
    res = proc.post_process_object_detection(
        out, threshold=0.3, target_sizes=sizes)[0]
    img = photo.copy()
    draw = ImageDraw.Draw(img)
    for s, l, b in zip(res["scores"], res["labels"], res["boxes"]):
        box = [round(v, 1) for v in b.tolist()]
        print(label, model.config.id2label[int(l)], f"{s:.2f}", box)
        draw.rectangle(box, outline=(255, 0, 0), width=3)
    img.save(lantern.work(f"ch21/ex4-{label}.png"))
