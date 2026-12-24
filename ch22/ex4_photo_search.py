"""Exercise 4: image search over the 24 generated photos."""
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, pipeline

from lantern import data

photos = data.photos()
images = [Image.open(p["path"]).convert("RGB") for p in photos]
cats = np.array([p["category"] for p in photos])


def score(v, name):
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    sims = v @ v.T
    np.fill_diagonal(sims, -1)              # never yourself
    nearest = sims.argmax(1)
    same = (cats[nearest] == cats).sum()
    print(f"{name:8} {same} of 24 nearest in the same category")
    return nearest


fe = pipeline("image-feature-extraction", model="facebook/dinov2-small")
dino = np.array([np.asarray(x)[0] for x in fe(images, pool=True)])
nearest = score(dino, "DINOv2")
mid = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
model, proc = AutoModel.from_pretrained(mid), AutoProcessor.from_pretrained(mid)
with torch.no_grad():
    out = model.get_image_features(**proc(images=images,
                                          return_tensors="pt"))
score(out.pooler_output.numpy(), "TinyCLIP")
for i in np.flatnonzero(cats[nearest] != cats):
    print(photos[i]["id"], cats[i], "->", photos[nearest[i]]["id"],
          cats[nearest[i]])
