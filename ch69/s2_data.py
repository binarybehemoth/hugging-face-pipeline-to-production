import re
from collections import Counter

from lantern import data, show

train, test = data.tickets("train"), data.tickets("test")
print("wrong training labels:", sum(t["noisy"] for t in train))
typed = Counter()
for t in test:                     # how the customer wrote the id
    if t["order_id"]:
        digits = t["order_id"][3:]
        found = re.search(rf"(?i)(?:ll-?)?{digits}", t["text"])[0]
        typed[re.sub(r"\d{5}", "NNNNN", found)] += 1
show.say(f"test order ids: {typed.total()}, typed as "
         + ", ".join(f"{k} {n}" for k, n in typed.most_common()))
named = [t["product"] for t in test if t["product"]]
print(f"test products named: {len(named)}, clearance items:",
      sum("(2025 Edition)" in p for p in named))
