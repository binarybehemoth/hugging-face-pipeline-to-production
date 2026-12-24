"""Exercise 2 of Chapter 25: how many binary candidates to rescore."""
import numpy as np
from sentence_transformers import (SentenceTransformer,
                                   quantize_embeddings)

from ch25.index import ensure_index, score_run, search
from lantern import data

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ids, matrix = ensure_index(MODEL)
model = SentenceTransformer(MODEL)
questions = data.questions()
gold = [q["passage_ids"] for q in questions]
queries = model.encode_query([q["question"] for q in questions],
                             normalize_embeddings=True)


def signs(packed):
    return np.unpackbits(packed, axis=1).astype(np.float32) * 2 - 1


bits = signs(quantize_embeddings(matrix, precision="ubinary"))
qbits = signs(quantize_embeddings(queries, precision="ubinary"))
for k in (5, 10, 15, 20, 25, 30, 40):
    rescored = []
    for i, row in enumerate(search(qbits, bits, range(416), k=k)):
        picked = [j for j, _ in row]
        exact = matrix[picked] @ queries[i]
        order = np.argsort(-exact, kind="stable")[:10]
        rescored.append([ids[picked[t]] for t in order])
    r = score_run(rescored, gold)
    print(f"rescore top {k:2}: recall@5 {r['recall@5']:.3f}  "
          f"recall@10 {r['recall@10']:.3f}  mrr@10 {r['mrr@10']:.3f}")
