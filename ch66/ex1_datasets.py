import re

from huggingface_hub import DatasetCard, scan_cache_dir
from huggingface_hub import try_to_load_from_cache
from lantern import show

section = re.compile(r"^#+ Licensing Information\s+(.+)", re.M)
link = re.compile(r"\[([^\]]+)\]\([^)]*\)")
repos = sorted(r.repo_id for r in scan_cache_dir().repos
               if r.repo_type == "dataset")
for repo in repos:
    path = try_to_load_from_cache(repo, "README.md",
                                  repo_type="dataset")
    if not isinstance(path, str):
        print(f"{'(no card)':13} {repo}")
        continue
    card = DatasetCard.load(path)
    lic = card.data.license
    lic = ", ".join(lic) if isinstance(lic, list) else lic
    print(f"{str(lic):13} {repo}")
    if lic in ("other", "unknown"):
        m = section.search(card.text)
        show.say(link.sub(r"\1", m[1]) if m else "(no section)",
                 indent="    ")
