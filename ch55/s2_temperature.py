import torch
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

from ch38.router import ensure_router

path = ensure_router()                     # the Chapter 38 router
tok = AutoTokenizer.from_pretrained(path)
teacher = AutoModelForSequenceClassification.from_pretrained(
    path, dtype=torch.float32).eval()
text = "I paid USD 73.95 for the stove and only got half back."
with torch.no_grad():
    logits = teacher(**tok(text, return_tensors="pt")).logits[0]
names = teacher.config.id2label
for T in (1, 2, 4):
    p = torch.softmax(logits / T, dim=-1)  # softened by T
    top = p.argsort(descending=True)[:4]
    cells = [f"{names[int(i)]} {p[i]:.2f}" for i in top]
    print(f"T={T}:", "  ".join(cells))
