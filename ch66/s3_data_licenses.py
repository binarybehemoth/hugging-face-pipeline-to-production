import re

from huggingface_hub import DatasetCard, try_to_load_from_cache
from lantern import show

datasets = ["PolyAI/banking77", "rajpurkar/squad", "openai/gsm8k",
            "stanfordnlp/imdb", "nyu-mll/glue", "dair-ai/emotion",
            "cornell-movie-review-data/rotten_tomatoes"]
section = re.compile(r"^#+ Licensing Information\s+(.+)", re.M)
link = re.compile(r"\[([^\]]+)\]\([^)]*\)")    # [text](url)
for repo in datasets:
    path = try_to_load_from_cache(repo, "README.md",
                                  repo_type="dataset")
    card = DatasetCard.load(path)
    lic = card.data.license
    lic = ", ".join(lic) if isinstance(lic, list) else lic
    print(f"{lic:13} {repo}")
    if lic in ("other", "unknown"):
        m = section.search(card.text)
        note = link.sub(r"\1", m[1]) if m else "(no section)"
        show.say(note, indent="    ")
