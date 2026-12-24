"""Exercise 2: link spans followed by "(2025 Edition)" to the
clearance item. Re-links the entities saved by s4_entities.py."""
import json

import lantern
from ch69.reader import link
from lantern import data

SUFFIX = " (2025 edition)"
test = data.tickets("test")
recs = json.loads(lantern.work("ch69/test_records.json").read_text())


def products(text, ents, edition_rule):
    found = set()
    for e in ents:
        if e["type"] != "PRODUCT":
            continue
        span = e["text"]
        after = text[e["end"]:e["end"] + len(SUFFIX)].lower()
        if edition_rule and after == SUFFIX:
            span += SUFFIX
        name = link(span.lower())
        if name:
            found.add(name)
    return found


named = [(t, r) for t, r in zip(test, recs) if t["product"]]
for rule in (False, True):
    ok = [t["product"] in products(t["text"], r["entities"], rule)
          for t, r in named]
    clear = [o for o, (t, _) in zip(ok, named) if "2025" in t["product"]]
    print(f"edition rule {rule!s:5}: linked {sum(ok)}/{len(ok)},"
          f" clearance {sum(clear)}/{len(clear)}")
before = [t["product"] in products(t["text"], r["entities"], False)
          for t, r in named]
after = [t["product"] in products(t["text"], r["entities"], True)
         for t, r in named]
print("regular products broken by the rule:",
      sum(b and not a for b, a in zip(before, after)))
