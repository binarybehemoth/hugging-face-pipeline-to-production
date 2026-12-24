import time

from sentence_transformers import SentenceTransformer

from ch25.index import ensure_index, score_run, search
from lantern import data

MODEL = "sentence-transformers/static-retrieval-mrl-en-v1"
model = SentenceTransformer(MODEL)
print([type(m).__name__ for m in model], model[0].embedding)
texts = [p["text"] for p in data.passages()]
start = time.perf_counter()
model.encode_document(texts)
print(f"416 passages: {time.perf_counter() - start:.2f} s")
questions = data.questions()
start = time.perf_counter()
for q in questions:
    model.encode_query(q["question"])
ms = (time.perf_counter() - start) / len(questions) * 1000
print(f"one question at a time: {ms:.2f} ms each")

ids, matrix = ensure_index(MODEL)
queries = model.encode_query([q["question"] for q in questions],
                             normalize_embeddings=True)
r = score_run(search(queries, matrix, ids),
              [q["passage_ids"] for q in questions])
print(f"recall@5 {r['recall@5']:.3f}  mrr@10 {r['mrr@10']:.3f}")
