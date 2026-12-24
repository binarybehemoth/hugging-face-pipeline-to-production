from huggingface_hub import HfApi
from transformers import CONFIG_MAPPING

from lantern import show

api = HfApi(token=False)
rows = []
for m in api.list_models(filter="custom_code", sort="downloads",
                         limit=5, expand=["config"]):
    kind = (m.config or {}).get("model_type")
    rows.append({"repository": m.id, "model_type": kind,
                 "native": kind in CONFIG_MAPPING})
show.table(rows)

info = api.model_info("microsoft/Florence-2-base",
                      files_metadata=True)
for s in info.siblings:
    if s.rfilename.endswith(".py"):
        print(f"  {s.rfilename:26} {s.size:>8,} bytes")
print("commit to pin:", info.sha)
