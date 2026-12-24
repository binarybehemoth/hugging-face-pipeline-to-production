import os

from huggingface_hub import HfApi

api = HfApi()                          # your login, with write
repo = "your-name/handbook-search-demo"
api.create_repo(repo, repo_type="space", space_sdk="gradio",
                space_hardware="zero-a10g", private=True,
                exist_ok=True)
api.add_space_secret(repo, "HF_TOKEN",       # read-only token
                     os.environ["READ_ONLY_TOKEN"])
api.upload_folder(repo_id=repo, repo_type="space",
                  folder_path="../work/ch74/release/"
                              "handbook-search-demo")
