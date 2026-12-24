"""Exercise 2: aggregation strategies of the NER pipeline for names."""
import re

import torch
from transformers import pipeline

import lantern

SIGN = re.compile(r"(?:Regards|Thanks|Many thanks|Best regards"
                  r"|Cheers|Best),\s+"
                  r"([A-Z][a-z]+(?: [A-Z][a-z]+)?)$")
close = re.compile(r"(regards|thanks|cheers|best),", re.I)
tickets = [t["text"] for t in lantern.data.tickets()]
signed = [(t, m[1]) for t in tickets if (m := SIGN.search(t))][:150]


def redact_names(ner, text):
    spans = [(o["start"], o["end"]) for o in ner(text)
             if o["entity_group"] == "PER"]
    last = len(text)
    for a, b in sorted(spans, reverse=True):
        if b <= last:
            text, last = text[:a] + "[NAME]" + text[b:], a
    return text


for strategy in ("simple", "first", "max", "average"):
    ner = pipeline("token-classification",
                   model="dslim/distilbert-NER",
                   aggregation_strategy=strategy, device="cpu",
                   dtype=torch.float32)
    red = [redact_names(ner, t) for t, _ in signed]
    missed = sum(n.split()[0] in r for r, (_, n) in zip(red, signed))
    whole = sum(bool(re.search(r",( ?\[NAME\])+$", r)) for r in red)
    hurt = sum(not close.search(r) for r in red)
    print(f"{strategy:8} replaced {whole}, in part {150 - whole - missed},"
          f" missed {missed}, closing word hit {hurt}")
