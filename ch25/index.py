"""The handbook index of Chapter 25 (reused in 26, 48 and 70).

ensure_index(model_id) -> (ids, matrix): the 416 passages of
lantern.data.passages() embedded by one model, saved under
lantern.work("ch25/index/<model>") and built on first use.
model_id is a Hub id or a local model folder (Chapter 48).
search() ranks passages by dot product; score_run() is the one
recall@k / MRR@10 scorer of the book.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import lantern
from lantern import data

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


def _label(model_id):
    """A Hub id as it is, a local folder by its name only."""
    path = Path(str(model_id))
    return path.name if path.is_dir() else str(model_id)


def _folder(model_id):
    path = Path(str(model_id))
    if path.is_dir():  # a local folder: its name and a path hash
        tag = hashlib.sha1(str(path.resolve()).encode())
        name = f"local--{path.name}-{tag.hexdigest()[:8]}"
    else:
        name = str(model_id).replace("/", "--")
    return lantern.work("ch25/index/" + name)


def _stamp(model_id):
    """Size and time of a local folder's files (None for Hub ids),
    so that a retrained local model gets a new index."""
    path = Path(str(model_id))
    if not path.is_dir():
        return None
    files = [f for f in path.rglob("*") if f.is_file()]
    return [sum(f.stat().st_size for f in files),
            max((f.stat().st_mtime_ns for f in files), default=0)]


def _fresh(folder, model_id):
    meta = folder / "meta.json"
    if not (meta.exists() and (folder / "passages.npy").exists()):
        return False
    saved = json.loads(meta.read_text())
    ids = json.loads((folder / "ids.json").read_text())
    return (saved.get("stamp") == _stamp(model_id)
            and ids == [p["id"] for p in data.passages()])


def _save(folder, model_id, ids, matrix, device):
    np.save(folder / "passages.npy", matrix)
    (folder / "ids.json").write_text(json.dumps(ids))
    meta = {"model_id": _label(model_id), "dim": matrix.shape[1],
            "passages": len(ids), "device": device,
            "stamp": _stamp(model_id)}
    (folder / "meta.json").write_text(json.dumps(meta))


def ensure_index(model_id=MODEL_ID, device=None):
    """(ids, matrix) of the passages; built on first use."""
    folder = _folder(model_id)
    if _fresh(folder, model_id):
        ids = json.loads((folder / "ids.json").read_text())
        return ids, np.load(folder / "passages.npy")
    print(f"building ch25/index for {_label(model_id)}: "
          "about 15 s on four CPU cores")
    return build_index(model_id, device=device)


def build_index(model_id=MODEL_ID, device=None, batch_size=32):
    """Embed the 416 handbook passages; save and return them."""
    from sentence_transformers import SentenceTransformer

    passages = data.passages()
    model = SentenceTransformer(str(model_id), device=device)
    matrix = model.encode_document(
        [p["text"] for p in passages], batch_size=batch_size,
        normalize_embeddings=True).astype(np.float32)
    ids = [p["id"] for p in passages]
    _save(_folder(model_id), model_id, ids, matrix,
          str(model.device))
    return ids, matrix


def search(query_vectors, matrix, ids, k=10):
    """Top k (id, score) per query; unit vectors: dot = cosine."""
    queries = np.asarray(query_vectors, dtype=np.float32)
    scores = queries @ matrix.T
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return [[(ids[j], float(scores[i, j])) for j in row]
            for i, row in enumerate(top)]


def score_run(ranked, gold, ks=(1, 3, 5, 10)):
    """recall@k: a gold passage among the first k; MRR@10."""
    hits = {k: 0 for k in ks}
    rr, n = 0.0, 0
    for row, wanted in zip(ranked, gold):
        if not wanted:  # unanswerable: no gold passage
            continue
        n += 1
        row = [r[0] if isinstance(r, tuple) else r for r in row]
        first = next((i for i, pid in enumerate(row)
                      if pid in wanted), None)
        for k in ks:
            hits[k] += first is not None and first < k
        if first is not None and first < 10:
            rr += 1 / (first + 1)
    out = {f"recall@{k}": hits[k] / n for k in ks}
    return {**out, "mrr@10": rr / n, "n": n}
