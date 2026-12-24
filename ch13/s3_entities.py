from collections import Counter, defaultdict

from transformers import pipeline

from lantern import data

ner = pipeline("token-classification",
               model="dslim/distilbert-NER",
               aggregation_strategy="first", device="cpu")
rows = data.ticket_entities("test")
preds = ner([r["text"] for r in rows], batch_size=16)
found, total = Counter(), Counter()
as_group = defaultdict(Counter)
for r, ents in zip(rows, preds):
    spans = {(e["start"], e["end"]): e["entity_group"]
             for e in ents}
    for s in r["spans"]:
        total[s["type"]] += 1
        group = spans.get((s["start"], s["end"]))
        if group:
            found[s["type"]] += 1
            as_group[s["type"]][group] += 1
print(len(rows), "messages,", sum(total.values()), "gold spans")
for typ in ("CARRIER", "PRODUCT", "ORDER", "MONEY", "DATE"):
    print(f"{typ:8} {found[typ]:3} of {total[typ]:3} exact,",
          dict(as_group[typ]))
