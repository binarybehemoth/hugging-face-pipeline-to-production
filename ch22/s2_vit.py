import torch
from datasets import load_dataset
from PIL import Image
from transformers import (AutoImageProcessor, pipeline,
                          AutoModelForImageClassification)

from lantern import data

mid = "google/vit-base-patch16-224"
clf = pipeline("image-classification", model=mid)
pot = Image.open(data.photos()[12]["path"])         # P-13
for r in clf(pot, top_k=2):                 # the two best labels
    print(f"{r['score']:.3f}", r["label"])

beans = load_dataset("AI-Lab-Makerere/beans", split="test")
leaf = beans[0]["image"]                    # angular_leaf_spot
proc = AutoImageProcessor.from_pretrained(mid)
model = AutoModelForImageClassification.from_pretrained(mid)
with torch.no_grad():
    logits = model(**proc(leaf, return_tensors="pt")).logits
p = logits.softmax(-1)[0]                   # 1,000 labels
print(f"{p.max():.3f}", model.config.id2label[p.argmax().item()])
