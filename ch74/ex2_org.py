from huggingface_hub import HfApi

from ch10.wire import dry
from ch74.release import PLAN

# Every value of PLAN that names the owner changes with OWNER.
for item in PLAN:
    keys = [k for k, v in item.items() if "your-name" in str(v)]
    print(item["name"], keys)
api = HfApi()
dry(api.create_repo, "your-org/ticket-router", private=True)
dry(api.create_collection, "Larch & Lantern support",
    namespace="your-org", private=True)
