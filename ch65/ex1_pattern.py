"""Exercise 1: a wider order-id pattern; recall and false hits."""
import re

import lantern

rows = lantern.data.ticket_entities("test")
for pattern in (r"\bLL-\d{5}\b", r"\b(?:LL-?)?\d{5}\b"):
    order = re.compile(pattern, re.IGNORECASE)
    caught = n = false = 0
    extra = []
    for r in rows:
        found = [m.span() for m in order.finditer(r["text"])]
        gold = [s for s in r["spans"] if s["type"] == "ORDER"]
        n += len(gold)
        caught += sum(any(a <= s["start"] and s["end"] <= b
                          for a, b in found) for s in gold)
        for a, b in found:
            if not any(s["start"] <= a and b <= s["end"]
                       for s in gold):
                false += 1
                extra.append(r["text"][a:b])
    print(f"{pattern:24} recall {caught}/{n}, false hits {false}",
          extra[:5])
