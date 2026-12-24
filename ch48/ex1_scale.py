"""Exercise 1: the scale of MNRL on the first batch of s4_mnrl.py."""
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from ch48.retriever import BASE, train_pairs

model = SentenceTransformer(BASE, device="cpu")
batch = train_pairs().select([0, 1, 5, 8])
q = model.encode_query(batch["anchor"], convert_to_tensor=True)
p = model.encode_document(batch["positive"], convert_to_tensor=True)
cos = q @ p.T
for scale in (1, 5, 20, 50, 100):
    rows = F.cross_entropy(scale * cos, torch.arange(4),
                           reduction="none")
    print(f"scale {scale:3}: rows {rows.numpy().round(3)}"
          f"  mean {rows.mean():.4f}")
