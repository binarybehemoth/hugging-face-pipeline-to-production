"""Chapter 69: read a support ticket the way the desk needs it."""
import re
from functools import lru_cache

from transformers import pipeline

from ch38.router import ensure_router
from ch40.entities import extract
from lantern import shop

_router = None


def pt_router(texts, batch_size=32):
    """(intent, probability) per text from the PyTorch router."""
    global _router
    if _router is None:                    # load once per process
        _router = pipeline("text-classification",
                           model=str(ensure_router()))
    out = _router(texts, batch_size=batch_size, truncation=True)
    return [(o["label"], o["score"]) for o in out]


ORDER_ID = re.compile(r"(?:LL)?-?(\d{5})", re.IGNORECASE)


def canon(span: str) -> str | None:
    """'ll46911' or '46911' -> 'LL-46911'; anything else: None."""
    m = ORDER_ID.fullmatch(span.strip())
    return f"LL-{m.group(1)}" if m else None


@lru_cache(maxsize=4096)                   # a lookup costs ~9 ms
def link(span: str) -> str | None:
    """The catalog name for a product span, or None."""
    return shop.product_info(span).get("name")


def read_tickets(texts, *, threshold=0.8, router=pt_router,
                 batch_size=32) -> list[dict]:
    """Intent, p, needs_person, orders, products, entities."""
    texts = list(texts)
    intents = router(texts, batch_size=batch_size)
    spans = extract(texts, batch_size)       # the entity model
    records = []
    for (intent, p), ents in zip(intents, spans):
        orders = {canon(e["text"]) for e in ents
                  if e["type"] == "ORDER"}
        products = {link(e["text"].lower()) for e in ents
                    if e["type"] == "PRODUCT"}
        records.append({
            "intent": intent, "p": round(p, 3),
            "needs_person": p < threshold,
            "orders": sorted(orders - {None}),
            "products": sorted(products - {None}),
            "entities": ents})
    return records
