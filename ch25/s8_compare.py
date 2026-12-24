"""Companion of Table 25.4 (quoted, not printed): three models on
the 72 answerable questions; encoding of the 416 passages timed
after a warm-up, on the CPU unless a GPU is visible."""
import time

from sentence_transformers import SentenceTransformer

from ch25.index import score_run, search
from lantern import data, show

INSTRUCTION = ("Represent this sentence for searching "
               "relevant passages: ")
passages = [p["text"] for p in data.passages()]
ids = [p["id"] for p in data.passages()]
questions = data.questions()
texts = [q["question"] for q in questions]
gold = [q["passage_ids"] for q in questions]
rows = []
for model_id, prompt in [
        ("sentence-transformers/all-MiniLM-L6-v2", None),
        ("BAAI/bge-small-en-v1.5", None),
        ("BAAI/bge-small-en-v1.5", INSTRUCTION),
        ("sentence-transformers/static-retrieval-mrl-en-v1", None)]:
    model = SentenceTransformer(
        model_id, prompts={"query": prompt} if prompt else None)
    model.encode_document(passages[:16])  # warm-up
    start = time.perf_counter()
    matrix = model.encode_document(passages,
                                   normalize_embeddings=True)
    seconds = time.perf_counter() - start
    queries = model.encode_query(texts, normalize_embeddings=True)
    r = score_run(search(queries, matrix, ids), gold)
    rows.append({"model": model_id.split("/")[1][:18]
                 + (" +instr" if prompt else ""),
                 "dims": matrix.shape[1], "r@1": r["recall@1"],
                 "r@5": r["recall@5"], "r@10": r["recall@10"],
                 "mrr@10": r["mrr@10"], "encode s": seconds})
show.table(rows, floats=3)
