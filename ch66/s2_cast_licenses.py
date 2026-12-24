from collections import Counter
from pathlib import Path

from huggingface_hub import ModelCard, try_to_load_from_cache
from lantern import show

repos = Path("models.txt").read_text().split()
counts, review, no_card = Counter(), [], []
for repo in repos:
    path = try_to_load_from_cache(repo, "README.md")
    if not isinstance(path, str):        # never fetched
        no_card.append(repo)
        continue
    card = ModelCard.load(path).data
    lic = card.license or "(none)"
    counts[lic] += 1
    if lic not in ("apache-2.0", "mit"):
        review.append([lic, repo])

print(f"{len(repos)} models, {len(repos) - len(no_card)} cards")
show.say(", ".join(f"{k} {n}" for k, n in counts.most_common()))
show.table(sorted(review), headers=["license", "read the terms"])
show.say("no card cached: " + ", ".join(no_card))
