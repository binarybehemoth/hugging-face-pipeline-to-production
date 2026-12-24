from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

from ch74.release import OWNER, REPOS

api = HfApi(token=False)                 # a stranger: no token
for name, kind in REPOS:
    try:
        info = api.repo_info(f"{OWNER}/{name}", repo_type=kind)
        seen = f"public, gated={info.gated}"
    except RepositoryNotFoundError as e:
        seen = f"{type(e).__name__} {e.response.status_code}"
    print(f"{kind:8}{name:24}{seen}")
