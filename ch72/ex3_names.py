"""Exercise 3: TinyCLIP with the 24 product names (CPU)."""
import torch
from PIL import Image
from transformers import pipeline

from lantern import data

photos = data.photos()
names = [p["product"] for p in photos]
category = {p["product"]: p["category"] for p in photos}
clip = pipeline("zero-shot-image-classification",
                model="wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M",
                device="cpu", dtype=torch.float32)
images = [Image.open(p["path"]).convert("RGB") for p in photos]
for template in ("a product photo of {}", "{}"):
    out = clip(images, candidate_labels=names,
               hypothesis_template=template, batch_size=8)
    best = [o[0]["label"] for o in out]
    same = sum(b == p["product"] for b, p in zip(best, photos))
    cat = sum(category[b] == p["category"]
              for b, p in zip(best, photos))
    print(f"{template!r}: product {same}/24, category {cat}/24")
