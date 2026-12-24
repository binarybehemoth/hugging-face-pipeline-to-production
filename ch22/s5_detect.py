import torch
from PIL import Image
from transformers import (AutoImageProcessor,
                          AutoModelForObjectDetection, pipeline)

from lantern import data

grid = Image.new("RGB", (1024, 1024))     # four generated photos
for k, i in enumerate((2, 6, 10, 22)):    # P-03 P-07 P-11 P-23
    photo = Image.open(data.photos()[i]["path"]).convert("RGB")
    grid.paste(photo, ((k % 2) * 512, (k // 2) * 512))
mid = "ustc-community/dfine-nano-coco"
found = pipeline("object-detection", model=mid)(grid)
print(", ".join(f"{r['label']} {r['score']:.2f}" for r in found))

proc = AutoImageProcessor.from_pretrained(mid)
model = AutoModelForObjectDetection.from_pretrained(mid)
with torch.no_grad():
    out = model(**proc(grid, return_tensors="pt"))
print(type(proc).__name__, tuple(out.logits.shape),
      tuple(out.pred_boxes.shape))
res = proc.post_process_object_detection(
    out, threshold=0.5, target_sizes=[(1024, 1024)])[0]
print(sorted(res), res["boxes"][0].round().tolist())
