import json
import re

import lantern
from ch69.reader import read_tickets
from lantern import data, hw

test = data.tickets("test")
texts = [t["text"] for t in test]
read_tickets(texts[:32])                       # load, warm up
with hw.peak() as pk:
    recs = read_tickets(texts)
print(f"{1000 * pk.seconds / len(texts):.1f} ms a ticket on"
      f" {hw.device()}, {pk.gpu_mb:,.0f} MB peak")
out = lantern.work("ch69/test_records.json")
out.write_text(json.dumps(recs))

def score(found):              # found: one set of ids per ticket
    ok = [f == {t["order_id"]} for t, f in zip(test, found)
          if t["order_id"]]
    bad = [bool(f) for t, f in zip(test, found)
           if not t["order_id"]]
    return (f"exact {sum(ok)}/{len(ok)},"
            f" invented {sum(bad)}/{len(bad)}")

print("spans upper-cased  ", score([{e["text"].upper() for e in
      r["entities"] if e["type"] == "ORDER"} for r in recs]))
print("spans with canon() ", score([set(r["orders"])
                                    for r in recs]))
for rx in (r"\bLL-\d{5}\b", r"\b(?:LL-?)?\d{5}\b"):
    print(f"{rx:19}", score([{"LL-" + m[-5:] for m in
                              re.findall(rx, t, re.I)}
                             for t in texts]))
zip_code = "Ship order 48213 to OR 97401."
print("a ZIP code:", read_tickets([zip_code])[0]["orders"])

named = [(t, r) for t, r in zip(test, recs) if t["product"]]
miss = [(t, r) for t, r in named
        if t["product"] not in r["products"]]
print(f"products linked {len(named) - len(miss)}/{len(named)};"
      f" misses {len(miss)}, of them clearance items",
      sum("2025" in t["product"] for t, _ in miss))
