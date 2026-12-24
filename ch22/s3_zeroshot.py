from datasets import load_dataset
from PIL import Image
from transformers import pipeline

from lantern import data

zs = pipeline("zero-shot-image-classification",
              model="wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M")
photos = data.photos()                      # 24 generated photos
images = [Image.open(p["path"]).convert("RGB") for p in photos]
gold = [p["category"] for p in photos]
cats = sorted(set(gold))                    # apparel, boots, ...
words = ["clothing", "a pair of boots", "a cooking pot",
         "a lantern", "a backpack", "a sleeping bag", "a tent",
         "a water bottle"]                  # in the order of cats
for labels in (cats, words):
    res = zs(images, candidate_labels=labels, batch_size=8)
    pred = [cats[labels.index(r[0]["label"])] for r in res]
    print(labels[:2], sum(map(str.__eq__, pred, gold)), "of 24")

beans = load_dataset("AI-Lab-Makerere/beans", split="test")
labels = ["a diseased leaf with angular brown spots",
          "a leaf with small rust-colored pustules",
          "a healthy green leaf"]
res = zs(list(beans["image"]), candidate_labels=labels,
         batch_size=16)
pred = [labels.index(r[0]["label"]) for r in res]
right = sum(map(int.__eq__, pred, list(beans["labels"])))
print(f"leaves {right / len(pred):.3f}",
      [pred.count(c) for c in (0, 1, 2)])
