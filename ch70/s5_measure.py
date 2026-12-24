from sentence_transformers import SentenceTransformer

import lantern
from ch25.index import ensure_index, score_run, search
from ch48.retriever import ensure_retriever
from ch50.metrics import bootstrap_ci
from ch70.search import HandbookSearch
from lantern import data, show

gold = [q for q in data.questions() if q["doc_ids"]]   # 72
wanted = [q["passage_ids"] for q in gold]
models = {"base bge-small": "BAAI/bge-small-en-v1.5",
          "48 hand-written": ensure_retriever()}
for name in ("synthetic", "round-trip", "synthetic+hand"):
    models["70 " + name] = lantern.work(f"ch70/bge-{name}")
runs = {}
for name, model_id in models.items():
    model = SentenceTransformer(str(model_id))
    ids, matrix = ensure_index(model_id)
    vecs = model.encode_query([q["question"] for q in gold],
                              normalize_embeddings=True)
    runs[name] = search(vecs, matrix, ids, k=10)
hs = HandbookSearch(ensure_retriever(), keep=10)  # + reranker
runs["48 + reranker"] = [
    [p["id"] for p in hs.search(q["question"])] for q in gold]


def mean(t, p):                     # bootstrap metric: mean of p
    return float(p.mean())


rr, rows = {}, []                   # reciprocal rank per question
for name, ranked in runs.items():
    rr[name] = [score_run([r], [w])["mrr@10"]
                for r, w in zip(ranked, wanted)]
    s = score_run(ranked, wanted)
    ci = bootstrap_ci(rr[name], rr[name], metric=mean)
    rows.append({"pipeline": name, "R@5": s["recall@5"],
                 "MRR@10": s["mrr@10"], "95% interval":
                 f"{ci['low']:.3f}-{ci['high']:.3f}"})
show.table(rows)
for a, b in [("48 hand-written", "base bge-small"),
             ("70 synthetic+hand", "48 hand-written"),
             ("48 + reranker", "48 hand-written")]:
    d = bootstrap_ci(rr[a], rr[a], metric=mean, y_pred_b=rr[b])
    print(f"{a} - {b}: {d['diff']:+.3f}"
          f" ({d['low']:+.3f}, {d['high']:+.3f})")
