"""Exercise 1: two more chunk sizes (120 and 240 words)."""
from sentence_transformers import SentenceTransformer

from ch25.index import score_run, search
from lantern import data, show

gold = [q for q in data.questions() if q["doc_ids"]]   # 72
base = SentenceTransformer("BAAI/bge-small-en-v1.5")
qvec = base.encode_query([q["question"] for q in gold],
                         normalize_embeddings=True)
rows = []
for max_words in (80, 120, 160, 240, 320):
    cut = data.passages(max_words=max_words)
    docs = base.encode_document([p["text"] for p in cut],
                                normalize_embeddings=True)
    doc_ids = [p["doc_id"] for p in cut]
    s = score_run(search(qvec, docs, doc_ids, k=10),
                  [q["doc_ids"] for q in gold])
    words = sorted(p["words"] for p in cut)
    rows.append({"max_words": max_words, "passages": len(cut),
                 "median words": words[len(words) // 2],
                 "R@1": s["recall@1"], "R@5": s["recall@5"],
                 "MRR@10": s["mrr@10"]})
show.table(rows)
