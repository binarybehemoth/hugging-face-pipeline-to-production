from huggingface_hub import duplicate_repo

repo = duplicate_repo("static-templates/transformers.js",
                      "your-name/browser-demo", repo_type="space",
                      private=True, space_hardware="cpu-basic")
print(repo.repo_id)
