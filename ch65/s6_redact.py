import re

import torch
from transformers import pipeline

import lantern
from ch40.entities import extract
from lantern import show

ORDER = re.compile(r"\bLL-\d{5}\b", re.IGNORECASE)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
ner = pipeline("token-classification",
               model="dslim/distilbert-NER",
               aggregation_strategy="simple", device="cpu",
               dtype=torch.float32)


def redact(text):
    spans = [(*m.span(), "[ORDER]")
             for m in ORDER.finditer(text)]
    spans += [(*m.span(), "[EMAIL]")
              for m in EMAIL.finditer(text)]
    spans += [(e["start"], e["end"], "[ORDER]")
              for e in extract([text])[0] if e["type"] == "ORDER"]
    spans += [(o["start"], o["end"], "[NAME]") for o in ner(text)
              if o["entity_group"] == "PER"]
    last = len(text)
    for a, b, tag in sorted(spans, reverse=True):
        if b <= last:              # skip spans that overlap
            text, last = text[:a] + tag + text[b:], a
    return text


ids = [(r["text"], s["text"])
       for r in lantern.data.ticket_entities("test")
       for s in r["spans"] if s["type"] == "ORDER"]
left = [s for t, s in ids if s in ORDER.sub("[ORDER]", t)]
gone = sum(s not in redact(t) for t, s in ids)
print(f"order ids: regex {len(ids) - len(left)}/{len(ids)},"
      f" redact {gone}/{len(ids)}")
show.say("regex missed: " + ", ".join(sorted(set(left))))

SIGN = re.compile(r"(?:Regards|Thanks|Many thanks|Best regards"
                  r"|Cheers|Best),\s+"
                  r"([A-Z][a-z]+(?: [A-Z][a-z]+)?)$")
tickets = {t["id"]: t["text"] for t in lantern.data.tickets()}
signed = [(t, m[1]) for t in tickets.values()
          if (m := SIGN.search(t))][:150]
red = [redact(t) for t, _ in signed]
missed = sum(n.split()[0] in r for r, (_, n) in zip(red, signed))
whole = sum(bool(re.search(r",( ?\[NAME\])+$", r)) for r in red)
close = re.compile(r"(regards|thanks|cheers|best),", re.I)
print(f"sign-off names (150): {whole} replaced,"
      f" {150 - whole - missed} in part, {missed} missed")
print("closing word replaced too:",
      sum(not close.search(r) for r in red))
show.say(redact(tickets["T-01919"]))
