from huggingface_hub import HfApi

api = HfApi()
repo = "your-name/ticket-router"
head = api.list_repo_commits(repo)[0].commit_id
api.create_branch(repo, branch="dev", revision=head)
api.create_tag(repo, tag="v1.0", revision=head)
