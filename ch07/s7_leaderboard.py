from huggingface_hub import HfApi

api = HfApi(token=False)
board = api.get_dataset_leaderboard(
    "SWE-bench/SWE-bench_Verified")
print("-- SWE-bench Verified:", len(board), "entries; top three")
for e in board[:3]:
    status = "verified" if e.verified else "unverified"
    print(f"{e.rank:2} {e.value:5.1f}  {status:10}  {e.model_id}")
prs = sum(1 for e in board if e.pull_request)
outside = sum(bool((e.source or {}).get("isExternal"))
              for e in board)
print(sum(e.verified for e in board), "verified;", prs,
      "via pull request;", outside, "cite an outside source")
