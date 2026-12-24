import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import (
    MultipleNegativesRankingLoss)

from ch48.retriever import BASE, train_pairs

model = SentenceTransformer(BASE, device="cpu")
loss = MultipleNegativesRankingLoss(model)      # scale=20.0
pairs = train_pairs()
for rows in ([0, 1, 5, 8], [0, 1, 2, 5]):   # 2nd: a passage twice
    batch = pairs.select(rows)
    q = model.encode_query(batch["anchor"],
                           convert_to_tensor=True)
    p = model.encode_document(batch["positive"],
                              convert_to_tensor=True)
    cos = q @ p.T                                # unit vectors
    print(cos.numpy().round(2))
    by_hand = F.cross_entropy(20.0 * cos, torch.arange(4))
    library = loss.compute_loss_from_embeddings([q, p], None)
    print(f"loss by hand {by_hand:.4f}, library {library:.4f}")
