from huggingface_hub import HfApi

api = HfApi()
repo = "your-name/ticket-router"
copy = api.duplicate_repo(repo, "your-name/copy", private=True)
api.delete_files(copy.repo_id, ["docs/*"])
api.delete_repo(copy.repo_id)
api.update_repo_settings(repo, gated="manual")
for req in api.list_pending_access_requests(repo):
    print(req.username, req.timestamp.date(), req.fields)
    api.accept_access_request(repo, req.username)
