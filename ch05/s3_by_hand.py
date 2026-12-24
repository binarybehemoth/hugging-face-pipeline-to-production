import torch
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

from lantern import data

repo = "MoritzLaurer/ModernBERT-base-zeroshot-v2.0"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(
    repo, device_map="auto")
labels = list(data.LABELS)
ticket = data.tickets("test")[7]["text"]
hypotheses = [f"This example is {label}." for label in labels]
batch = tok([ticket] * len(labels), hypotheses, padding=True,
            return_tensors="pt").to(model.device)
with torch.inference_mode():
    logits = model(**batch).logits
print("input_ids", tuple(batch["input_ids"].shape),
      "| logits", tuple(logits.shape), logits.dtype)
print("id2label", model.config.id2label)
scores = logits[:, 0].float().softmax(dim=0)
for i in scores.argsort(descending=True)[:3].tolist():
    print(f"  {labels[i]:17} {scores[i]:.3f}")
