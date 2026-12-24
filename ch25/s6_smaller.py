import json

import numpy as np
from sentence_transformers import (SentenceTransformer,
                                   quantize_embeddings)

import lantern
from ch25.index import ensure_index, score_run, search
from lantern import data, show

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ids, matrix = ensure_index(MODEL)
model = SentenceTransformer(MODEL)
questions = data.questions()
gold = [q["passage_ids"] for q in questions]
queries = model.encode_query([q["question"] for q in questions],
                             normalize_embeddings=True)
rows = []


def measure(variant, nbytes, ranked):
    r = score_run(ranked, gold)
    rows.append({"variant": variant, "bytes": f"{nbytes:,}",
                 "recall@5": r["recall@5"],
                 "mrr@10": r["mrr@10"]})


def unit(x):  # back to length 1 after slicing
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def signs(packed):  # 48 bytes -> 384 values of -1 or +1
    bits = np.unpackbits(packed, axis=1).astype(np.float32)
    return bits * 2 - 1


measure("float32, 384 dims", matrix.nbytes,
        search(queries, matrix, ids))
for dim in (256, 128, 64):
    part = unit(matrix[:, :dim])
    measure(f"float32, first {dim}", part.nbytes,
            search(unit(queries[:, :dim]), part, ids))
int8 = quantize_embeddings(matrix, precision="int8",
                           calibration_embeddings=matrix)
q8 = quantize_embeddings(queries, precision="int8",
                         calibration_embeddings=matrix)
measure("int8", int8.nbytes, search(q8, int8.astype("f4"), ids))
bits = quantize_embeddings(matrix, precision="ubinary")
qbits = signs(quantize_embeddings(queries, precision="ubinary"))
measure("binary", bits.nbytes, search(qbits, signs(bits), ids))

rescored = []
candidates = search(qbits, signs(bits), range(416), k=40)
for i, row in enumerate(candidates):
    picked = [j for j, _ in row]
    exact = matrix[picked] @ queries[i]
    order = np.argsort(-exact, kind="stable")[:10]
    rescored.append([ids[picked[t]] for t in order])
measure("binary top 40, rescored", bits.nbytes, rescored)
show.table(rows, align="lrrr")
lantern.work("ch25/smaller.json").write_text(json.dumps(rows))
