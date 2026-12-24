from huggingface_hub import HfApi

api = HfApi()
repo = "your-name/ticket-router"
info = api.upload_file(
    path_or_fileobj=b'{"0": "shipping"}\n', repo_id=repo,
    path_in_repo="labels.json", commit_message="Fix label 0",
    create_pr=True)
api.upload_file(
    path_or_fileobj=b"Ids: see labels.json\n", repo_id=repo,
    path_in_repo="LABELS.md", commit_message="Explain",
    revision=info.pr_revision)
num = info.pr_num
api.comment_discussion(repo, num, "Checked on the test split.")
api.merge_pull_request(repo, num, comment="Merged for v1.1")
print(num, api.get_discussion_details(repo, num).status)
