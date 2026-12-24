import json
import re

from lantern import shop
from ch63.desk import score


def lookup(question: str) -> str:
    """No model: dump the order the question names, if any."""
    m = re.search(r"LL-\d{5}", question)
    return json.dumps(shop.get_order(m.group())) if m else ""


for fn in (lambda q: "I don't know.", lookup):
    r = score(fn, show=False)
    print(r["right"], "of", r["total"],
          [row["task"] for row in r["rows"] if row["ok"]])
