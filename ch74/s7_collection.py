from huggingface_hub import HfApi

import lantern
from ch74.release import OWNER, REPOS

api = HfApi()
coll = api.create_collection("Larch & Lantern support",
                             namespace=OWNER, private=True,
                             exists_ok=True)
for name, kind in REPOS:
    api.add_collection_item(coll.slug, f"{OWNER}/{name}", kind,
                            exists_ok=True)
api.add_collection_item(coll.slug, "2502.02737", "paper",
                        note="The paper of the assistant's base",
                        exists_ok=True)
lantern.work("ch74/collection.txt").write_text(coll.slug)
