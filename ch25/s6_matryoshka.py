import json

from sentence_transformers import SentenceTransformer

import lantern
from ch25.index import score_run, search
from lantern import data, show

model = SentenceTransformer(
    "sentence-transformers/static-retrieval-mrl-en-v1")
passages = [p["text"] for p in data.passages()]
ids = [p["id"] for p in data.passages()]
questions = [q["question"] for q in data.questions()]
gold = [q["passage_ids"] for q in data.questions()]
rows = []
for dim in (1024, 512, 256, 128, 64):
    docs = model.encode_document(passages, truncate_dim=dim,
                                 normalize_embeddings=True)
    queries = model.encode_query(questions, truncate_dim=dim,
                                 normalize_embeddings=True)
    r = score_run(search(queries, docs, ids), gold)
    rows.append({"dimensions": dim, "bytes": f"{docs.nbytes:,}",
                 "recall@5": r["recall@5"],
                 "mrr@10": r["mrr@10"]})
show.table(rows, align="rrrr")
lantern.work("ch25/matryoshka.json").write_text(json.dumps(rows))
