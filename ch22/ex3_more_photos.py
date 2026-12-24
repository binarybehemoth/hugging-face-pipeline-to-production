"""Exercise 3: the COCO detector on four other generated photos."""
from PIL import Image
from transformers import pipeline

from lantern import data

det = pipeline("object-detection",
               model="ustc-community/dfine-nano-coco")
for i in (4, 12, 15, 21):                 # P-05 P-13 P-16 P-22
    p = data.photos()[i]
    found = det(Image.open(p["path"]).convert("RGB"))
    print(p["id"], p["category"], [(r["label"], round(r["score"], 2))
                                   for r in found])
coco = set(det.model.config.id2label.values())
for word in ("backpack", "bottle", "cup", "bowl", "umbrella", "tent",
             "boot", "lantern", "sleeping bag", "hat"):
    print(word, word in coco)
