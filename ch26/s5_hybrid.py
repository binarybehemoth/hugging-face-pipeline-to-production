import re

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from ch25.index import ensure_index, score_run, search
from lantern import data, show


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


passages = data.passages()
qs = [q for q in data.questions() if q["passage_ids"]]
gold = [set(q["passage_ids"]) for q in qs]
ids, matrix = ensure_index()
emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
qv = emb.encode_query([q["question"] for q in qs],
                      normalize_embeddings=True)
dense = [[i for i, _ in hits] for hits in search(qv, matrix, ids, 50)]

bm25 = BM25Okapi([words(p["text"]) for p in passages])
keyword = []
for q in qs:
    scores = bm25.get_scores(words(q["question"]))
    keyword.append([ids[j] for j in scores.argsort()[::-1][:50]])


def rrf(runs, k=60):
    fused = {}
    for run in runs:
        for rank, pid in enumerate(run):
            fused[pid] = fused.get(pid, 0) + 1 / (k + rank + 1)
    return sorted(fused, key=fused.get, reverse=True)


hybrid = [rrf([d, b]) for d, b in zip(dense, keyword)]
runs = {"dense": dense, "BM25": keyword, "hybrid": hybrid}
rows = []
for kind in ("numeric", "fact", "procedure", "comparison", "all"):
    sel = [i for i, q in enumerate(qs)
           if kind in (q["type"], "all")]
    row = {"recall@5": f"{kind} ({len(sel)})"}
    for name, run in runs.items():
        s = score_run([run[i] for i in sel],
                      [gold[i] for i in sel])
        row[name] = s["recall@5"]
    rows.append(row)
show.table(rows)
for name, run in runs.items():
    s = score_run(run, gold)
    print(f"{name}: R@1 {s['recall@1']:.3f},",
          f"MRR@10 {s['mrr@10']:.3f}")
