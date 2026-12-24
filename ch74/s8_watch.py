from huggingface_hub import HfApi

api = HfApi(token=False)
repo = "HuggingFaceTB/SmolLM2-360M-Instruct"   # yours, after 74.6
info = api.model_info(repo, expand=["downloads",
                                    "downloadsAllTime", "likes"])
print(f"downloads {info.downloads:,} in 30 days, "
      f"{info.downloads_all_time:,} in all; likes {info.likes}")
threads = list(api.get_repo_discussions(repo))
print(f"open threads {sum(d.status == 'open' for d in threads)}"
      f" of {len(threads)},"
      f" {sum(d.is_pull_request for d in threads)} pull requests")
