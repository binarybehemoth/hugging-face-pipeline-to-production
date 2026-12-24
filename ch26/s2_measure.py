import time

from sentence_transformers import CrossEncoder, SentenceTransformer

from ch25.index import ensure_index, score_run, search
from lantern import data, hw, show

text = {p["id"]: p["text"] for p in data.passages()}
qs = [q for q in data.questions() if q["passage_ids"]]
gold = [set(q["passage_ids"]) for q in qs]
ids, matrix = ensure_index()
emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
qv = emb.encode_query([q["question"] for q in qs],
                      normalize_embeddings=True)
dense = [[i for i, _ in hits] for hits in search(qv, matrix, ids, 20)]


def row(name, ranked, ms=0):
    s = score_run(ranked, gold)
    return {"run": name, "R@1": s["recall@1"], "R@5": s["recall@5"],
            "MRR@10": s["mrr@10"], "ms/question": round(ms)}


rows = [row("dense only", dense)]
dev = hw.device()
L6 = "cross-encoder/ms-marco-MiniLM-L6-v2"
TINY = "cross-encoder/ms-marco-TinyBERT-L2-v2"
for model_id, depth, device in [(L6, 10, dev), (L6, 20, dev),
                                (TINY, 20, dev), (L6, 20, "cpu"),
                                (TINY, 20, "cpu")]:
    ce = CrossEncoder(model_id, device=device)
    start = time.perf_counter()
    ranked = []
    for q, cand in zip(qs, dense):
        docs = [text[i] for i in cand[:depth]]
        hits = ce.rank(q["question"], docs)
        ranked.append([cand[h["corpus_id"]] for h in hits])
    ms = (time.perf_counter() - start) * 1000 / len(qs)
    name = model_id.split("marco-")[1]
    rows.append(row(f"{name} top {depth}, {device}", ranked, ms))
show.table(rows)
