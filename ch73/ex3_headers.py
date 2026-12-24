"""Exercise 3: the Space card with custom_headers, checked by the Hub."""
from huggingface_hub import SpaceCard

import lantern
from ch73.page import ensure_static_space

card = SpaceCard.load(ensure_static_space() / "README.md")
card.data.custom_headers = {
    "cross-origin-embedder-policy": "require-corp",
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-resource-policy": "cross-origin"}
out = lantern.work("ch73/ex3/README.md")
card.save(out)
SpaceCard.load(out).validate(repo_type="space")     # asks the Hub
print(out.read_text(encoding="utf-8").strip())
print("valid")
