from huggingface_hub import HfApi

import lantern

api = HfApi()
repo = api.create_repo("your-name/ticket-router", private=True,
                       exist_ok=True).repo_id
run = lantern.work("ch10/training-run")
info = api.upload_folder(
    repo_id=repo, folder_path=run,
    ignore_patterns=["*.bin", "checkpoint-*", "runs/*", ".env"],
    commit_message="Ticket router: weights and config")
print(info.oid[:8], info.commit_url)
api.upload_file(path_or_fileobj=b"Owner: the support lead\n",
                path_in_repo="docs/OWNER.txt", repo_id=repo)
