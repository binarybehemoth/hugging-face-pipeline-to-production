"""Exercise 1 of Chapter 25: bge-small against all-MiniLM."""
from sentence_transformers import SentenceTransformer

from ch25.index import ensure_index, score_run, search
from lantern import data

questions = data.questions()
gold = [q["passage_ids"] for q in questions]
misses = {}
for model_id in ["sentence-transformers/all-MiniLM-L6-v2",
                 "BAAI/bge-small-en-v1.5"]:
    ids, matrix = ensure_index(model_id)
    model = SentenceTransformer(model_id)
    vectors = model.encode_query([q["question"] for q in questions],
                                 normalize_embeddings=True)
    ranked = search(vectors, matrix, ids)
    r = score_run(ranked, gold)
    print(model_id.split("/")[1],
          " ".join(f"{k} {v:.3f}" for k, v in r.items() if k != "n"))
    misses[model_id] = {
        q["id"] for q, row in zip(questions, ranked)
        if q["passage_ids"]
        and not any(p in q["passage_ids"] for p, _ in row[:5])}
mini, bge = misses.values()
print("missed by both:", sorted(mini & bge))
print("fixed by bge-small:", sorted(mini - bge))
print("new misses of bge-small:", sorted(bge - mini))
