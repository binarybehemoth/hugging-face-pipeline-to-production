from huggingface_hub import HfApi

import lantern

R = "HuggingFaceTB/SmolLM2-135M-Instruct"
api = HfApi(token=False)
refs = api.list_repo_refs(R, include_pull_requests=True)
print("branches:", [b.name for b in refs.branches],
      "tags:", [t.name for t in refs.tags],
      "pull requests:", len(refs.pull_requests))
commits = api.list_repo_commits(R)
print(len(commits), "commits from", commits[-1].created_at.date(),
      "to", commits[0].created_at.date())
cache = lantern.work("ch06/cache")
for name in ["main", "refs/pr/23", "12fd25f"]:
    rev = api.resolve_revision(R, revision=name, cache_dir=cache)
    print(f"{name:10} -> {rev.resolved}")
