"""Companion of 25.5 (quoted, not printed): the library's own
evaluator and util.semantic_search give what ch25.index gives."""
import time

import torch
from sentence_transformers import SentenceTransformer, util
from sentence_transformers.sentence_transformer.evaluation import (
    InformationRetrievalEvaluator)

from ch25.index import ensure_index, search
from lantern import data

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL)
answerable = [q for q in data.questions() if q["passage_ids"]]
evaluator = InformationRetrievalEvaluator(
    queries={q["id"]: q["question"] for q in answerable},
    corpus={p["id"]: p["text"] for p in data.passages()},
    relevant_docs={q["id"]: set(q["passage_ids"])
                   for q in answerable},
    name="handbook", accuracy_at_k=[1, 5, 10],
    precision_recall_at_k=[5, 10], mrr_at_k=[10], ndcg_at_k=[10],
    map_at_k=[10])
start = time.perf_counter()
result = evaluator(model)
print(f"evaluator: {time.perf_counter() - start:.1f} s, primary "
      f"metric {evaluator.primary_metric}")
for key in ["accuracy@1", "accuracy@5", "accuracy@10", "recall@5",
            "recall@10", "mrr@10", "ndcg@10"]:
    print(f"  {key:12} {result['handbook_cosine_' + key]:.4f}")

ids, matrix = ensure_index(MODEL)
queries = model.encode_query([q["question"] for q in answerable],
                             normalize_embeddings=True)
start = time.perf_counter()
hits = util.semantic_search(torch.from_numpy(queries),
                            torch.from_numpy(matrix), top_k=10)
ms = (time.perf_counter() - start) * 1000
mine = search(queries, matrix, ids, k=10)
same = all([ids[h["corpus_id"]] for h in a] == [p for p, _ in b]
           for a, b in zip(hits, mine))
print(f"util.semantic_search: {ms:.1f} ms, same top 10: {same}")
