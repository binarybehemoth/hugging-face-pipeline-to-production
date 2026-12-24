"""Exercise 1: how much of TinyCLIP's zero-shot score is the wording."""
from datasets import load_dataset
from PIL import Image
from transformers import pipeline

from lantern import data

zs = pipeline("zero-shot-image-classification",
              model="wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M")
photos = data.photos()
images = [Image.open(p["path"]).convert("RGB") for p in photos]
gold = [p["category"] for p in photos]
cats = sorted(set(gold))   # apparel boots cookware lights packs ...
wordings = {
    "catalog": ["gloves, hat or socks", "hiking boots",
                "camping cookware", "a camping lantern",
                "a hiking backpack", "a sleeping bag",
                "a camping tent", "water filter gear"],
    "plain": ["clothes", "shoes", "a pot", "a lamp", "a bag",
              "a bag for sleeping", "a tent", "a bottle"]}
for name, labels in wordings.items():
    res = zs(images, candidate_labels=labels, batch_size=8)
    pred = [cats[labels.index(r[0]["label"])] for r in res]
    print("photos", name, sum(map(str.__eq__, pred, gold)), "of 24")

beans = load_dataset("AI-Lab-Makerere/beans", split="test")
truth = list(beans["labels"])
leaf_sets = {
    "class names": ["angular leaf spot", "bean rust", "healthy"],
    "bean leaf": ["a bean leaf with angular leaf spot",
                  "a bean leaf with rust", "a healthy bean leaf"]}
for name, labels in leaf_sets.items():
    res = zs(list(beans["image"]), candidate_labels=labels,
             batch_size=16)
    pred = [labels.index(r[0]["label"]) for r in res]
    acc = sum(map(int.__eq__, pred, truth)) / len(truth)
    print(f"leaves {name}: {acc:.3f}",
          [pred.count(c) for c in (0, 1, 2)])
