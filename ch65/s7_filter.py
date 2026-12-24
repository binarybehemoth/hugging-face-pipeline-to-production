import torch
from transformers import pipeline

import lantern
from lantern import show

clf = pipeline("text-classification",
               model="minuva/MiniLMv2-toxic-jigsaw", top_k=None,
               device="cpu", dtype=torch.float32)
texts = [
    "Where is my order LL-48213? It was due on Monday.",
    "This stove is garbage and so is your useless support team.",
    "You people are idiots. Refund me now or you will regret it.",
    "The tent pole snapped and I nearly got hurt. Dangerous!",
    "Your assistant told me to kill the process. Is that safe?"]
for text, scores in zip(texts, clf(texts)):
    top = sorted(scores, key=lambda d: -d["score"])[:2]
    labels = " ".join(f"{d['label']} {d['score']:.3f}"
                      for d in top)
    print(f"{show.cut(text, 34):36}{labels}")

tickets = [t["text"] for t in lantern.data.tickets("test")]
toxic = [max(d["score"] for d in s)
         for s in clf(tickets, batch_size=32)]
worst = max(range(len(tickets)), key=toxic.__getitem__)
print("test tickets at 0.5 or above:",
      sum(x >= 0.5 for x in toxic), "of", len(tickets))
text = show.cut(tickets[worst], 50)
print(f"highest {toxic[worst]:.3f}: {text}")
