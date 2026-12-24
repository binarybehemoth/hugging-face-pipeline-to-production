from huggingface_hub import HfApi

import lantern
from ch74.release import OWNER, REPOS

api = HfApi()
for name, kind in REPOS:          # data, models, Spaces: in order
    gate = "auto" if name == "lantern-assistant" else None
    api.update_repo_settings(f"{OWNER}/{name}", repo_type=kind,
                             visibility="public", gated=gate)
slug = lantern.work("ch74/collection.txt").read_text()
api.update_collection_metadata(slug, private=False)
