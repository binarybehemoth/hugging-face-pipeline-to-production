import time

from sentence_transformers import MultiVectorEncoder

from ch25.index import score_run
from lantern import data

passages = data.passages()
qs = [q for q in data.questions() if q["passage_ids"]]
mv = MultiVectorEncoder("answerdotai/answerai-colbert-small-v1")
docs = mv.encode_document([p["text"] for p in passages])
start = time.perf_counter()
qv = mv.encode_query([q["question"] for q in qs])
top = mv.similarity(qv, docs).argsort(dim=1, descending=True)
ms = (time.perf_counter() - start) * 1000 / len(qs)
n = sum(len(d) for d in docs)
print(qv[0].shape, docs[0].shape, n, "vectors,", round(ms), "ms")
ranked = [[passages[j]["id"] for j in r[:10]] for r in top.tolist()]
s = score_run(ranked, [set(q["passage_ids"]) for q in qs])
print(f"R@1 {s['recall@1']:.3f} R@5 {s['recall@5']:.3f}",
      f"MRR@10 {s['mrr@10']:.3f}")
