from sentence_transformers import CrossEncoder, SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import (
    InformationRetrievalEvaluator)

from ch25.index import ensure_index, search
from lantern import data

text = {p["id"]: p["text"] for p in data.passages()}
qs = data.questions()
ev = InformationRetrievalEvaluator(
    queries={q["id"]: q["question"] for q in qs}, corpus=text,
    relevant_docs={q["id"]: set(q["passage_ids"]) for q in qs},
    name="handbook")
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2")
res = ev(model)
print(ev.primary_metric, f"{res[ev.primary_metric]:.4f}")
print(*(f"{k} {res['handbook_cosine_' + k]:.4f}" for k in
        ("accuracy@1", "accuracy@5", "recall@5", "mrr@10")))

# Can the reranker's best score spot the unanswerable questions?
ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
ids, matrix = ensure_index()
qv = model.encode_query([q["question"] for q in qs],
                        normalize_embeddings=True)
best = {True: [], False: []}
for q, hits in zip(qs, search(qv, matrix, ids, 20)):
    scores = ce.predict([(q["question"], text[i]) for i, _ in hits])
    best[bool(q["passage_ids"])].append(float(scores.max()))
cut = max(best[False])
print(f"unanswerable: best reranker score at most {cut:.2f}")
print(sum(s <= cut for s in best[True]), "of 72 answerable as low")
