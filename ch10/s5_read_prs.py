from collections import Counter

from huggingface_hub import HfApi, get_session

R = "HuggingFaceTB/SmolLM2-135M-Instruct"
api = HfApi(token=False)
prs = api.get_repo_discussions(R, discussion_type="pull_request")
print(sorted(Counter(d.status for d in prs).items()))
pr = api.get_discussion_details(R, 10)
print(pr.num, pr.status, pr.git_reference, "->", pr.target_branch)
print("merged as", pr.merge_commit_oid[:8], "events:",
      [type(e).__name__[10:] for e in pr.events])
diff = get_session().get(pr.diff_url).text.splitlines()
for line in diff[:1] + diff[6:10]:
    print("  ", line[:44])
