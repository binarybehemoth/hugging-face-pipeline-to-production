"""Redaction of order ids, email addresses and names (section 65.6).

`redact(text)` is the function printed in 65.6: two regular expressions,
the shop's entity model of Chapter 40 for ORDER spans (`ch40.entities.extract`)
and `dslim/distilbert-NER` for PER spans. Both models load on first use;
pass `models=False` for the patterns alone (no model, microseconds per text).
Measured in 65.6 (test tickets, CPU): order ids 123/123 with the entity model
(regex alone 112/123); sign-off names 135/150 replaced, 5 in part, 10 missed;
the closing word ("Regards") was replaced as well in 28 of 150.
"""
import re

ORDER = re.compile(r"\bLL-\d{5}\b", re.IGNORECASE)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_ner = None


def _people(text):
    global _ner
    if _ner is None:
        import torch
        from transformers import pipeline
        _ner = pipeline("token-classification",
                        model="dslim/distilbert-NER",
                        aggregation_strategy="simple", device="cpu",
                        dtype=torch.float32)
    return [(o["start"], o["end"], "[NAME]") for o in _ner(text)
            if o["entity_group"] == "PER"]


def redact(text: str, models: bool = True) -> str:
    """Replace order ids, emails and (with models) names by tags."""
    if not text:
        return text
    spans = [(*m.span(), "[ORDER]") for m in ORDER.finditer(text)]
    spans += [(*m.span(), "[EMAIL]") for m in EMAIL.finditer(text)]
    if models:
        from ch40.entities import extract
        spans += [(e["start"], e["end"], "[ORDER]")
                  for e in extract([text])[0] if e["type"] == "ORDER"]
        spans += _people(text)
    last = len(text)
    for a, b, tag in sorted(spans, reverse=True):
        if b <= last:              # skip spans that overlap
            text, last = text[:a] + tag + text[b:], a
    return text
