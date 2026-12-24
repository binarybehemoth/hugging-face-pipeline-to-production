from collections import Counter

from huggingface_hub import DatasetCard

import lantern
from lantern import data

repo = lantern.work("ch35/larch-tickets")          # after s4
card = DatasetCard.load(repo / "README.md")
counts = Counter(t["label"] for t in data.tickets("train"))
table = ["| Label | Train tickets |", "|---|---|"]
table += [f"| `{name}` | {counts[name]:,} |"
          for name in data.LABELS]
section = ("\n## Tickets per label (train)\n"
           + "\n".join(table) + "\n")
card.text = card.text.replace("\n## Known issues", section +
                              "\n## Known issues")
card.save(lantern.work("ch35/ex2/README.md"))
print("\n".join(table))
print("sum:", sum(counts.values()))
print("validate():", card.validate())
