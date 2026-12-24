"""Exercise 3 of Chapter 25: the closest tickets with different labels."""
import torch
from sentence_transformers import SentenceTransformer

from lantern import data, show

tickets = data.tickets("test")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vectors = model.encode([t["text"] for t in tickets],
                       convert_to_tensor=True,
                       normalize_embeddings=True)
scores = model.similarity(vectors, vectors)
scores.fill_diagonal_(-1)
labels = [t["label"] for t in tickets]
pairs = []
for flat in torch.argsort(scores.flatten(), descending=True)[:4000]:
    i, j = divmod(int(flat), len(tickets))
    if i < j and labels[i] != labels[j]:
        pairs.append((float(scores[i, j]), i, j))
    if len(pairs) == 3:
        break
same = sum(labels[i] == labels[j] for i, j in
           [divmod(int(f), len(tickets)) for f in
            torch.argsort(scores.flatten(), descending=True)[:400:2]])
print(f"of the 200 closest pairs, {same} share a label")
for score, i, j in pairs:
    print(f"{score:.3f}")
    for k in (i, j):
        show.say(f"  {tickets[k]['id']} {labels[k]}: "
                 f"{show.cut(tickets[k]['text'], 120)}")
