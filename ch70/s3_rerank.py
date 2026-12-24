import lantern
from ch48.retriever import ensure_retriever
from ch70.search import RERANKER, HandbookSearch
from lantern import data, hw, show

gold = [q for q in data.questions() if q["doc_ids"]]   # 72
tuned = str(lantern.work("ch48/reranker-handbook"))    # 48.8
runs = [("retriever alone", 3, RERANKER),
        ("rerank top 10", 10, RERANKER),
        ("rerank top 20", 20, RERANKER),
        ("rerank top 40", 40, RERANKER),
        ("top 10, tuned reranker", 10, tuned)]
rows = []
for name, depth, reranker in runs:
    hs = HandbookSearch(ensure_retriever(), reranker=reranker,
                        depth=depth)
    hs.search("warm-up")                 # load the models first
    with hw.Timer() as t:
        found = [hs.search(q["question"]) for q in gold]
    hit = sum(bool(set(q["doc_ids"]) & {p["doc_id"] for p in f})
              for q, f in zip(gold, found))
    rows.append({"set-up": name, "gold doc in top 3": f"{hit}/72",
                 "ms a question": round(1000 * t.seconds / 72)})
show.table(rows)
