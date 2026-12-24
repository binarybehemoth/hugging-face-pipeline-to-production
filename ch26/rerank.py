"""Rerank passages with a cross-encoder (Chapter 26; used by 70)."""
from functools import lru_cache

from sentence_transformers import CrossEncoder

MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"


@lru_cache(maxsize=4)
def load(model_id=MODEL_ID, device=None):
    """One CrossEncoder per (model, device), loaded once."""
    return CrossEncoder(model_id, device=device)


def rerank(query, passages, model_id=MODEL_ID, top_k=None,
           device=None):
    """(passage, score) pairs, best first; the score is the
    model's raw logit. passages: a list of texts, or a dict
    id -> text, in which case the ids are returned."""
    keys = list(passages)
    texts = ([passages[k] for k in keys]
             if isinstance(passages, dict) else keys)
    hits = load(model_id, device).rank(query, texts, top_k=top_k)
    return [(keys[h["corpus_id"]], h["score"]) for h in hits]
