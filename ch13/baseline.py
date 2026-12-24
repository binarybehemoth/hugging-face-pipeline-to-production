"""Chapter 13: the zero-shot ticket router, the baseline."""
import torch
from transformers import pipeline

ROUTER_MODEL = "MoritzLaurer/ModernBERT-base-zeroshot-v2.0"
TEMPLATE = "This customer message is about {}."
PHRASES = {
    "shipping": "shipping and delivery",
    "returns": "returning or exchanging an item",
    "refund": "a refund",
    "defect": "a defective product",
    "product_question": "a question about a product",
    "order_change": "changing or canceling an order",
    "account": "the customer's account",
    "other": "something else",
}
_router = None


def zero_shot_router(texts: list[str]) -> list[str]:
    """Route each text to one of lantern.data.LABELS."""
    global _router
    if _router is None:
        cpu = not torch.cuda.is_available()
        _router = pipeline(
            "zero-shot-classification", model=ROUTER_MODEL,
            **({"dtype": torch.float32} if cpu else {}))
    back = {phrase: label for label, phrase in PHRASES.items()}
    out = _router(list(texts), candidate_labels=list(back),
                  hypothesis_template=TEMPLATE, batch_size=16)
    return [back[o["labels"][0]] for o in out]
