from datasets import load_dataset
from transformers import pipeline

sst2 = load_dataset("nyu-mll/glue", "sst2", split="validation")
clf = pipeline(
    "text-classification",
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english")
preds = clf(list(sst2["sentence"]), batch_size=32)
hits = [(p["label"] == "POSITIVE") == (y == 1)
        for p, y in zip(preds, sst2["label"])]
acc = sum(hits) / len(hits)
print(f"accuracy on {len(hits)} sentences: {acc:.3f}")
