from huggingface_hub import HfApi

api = HfApi(token=False)    # anonymous, even when logged in
calls = [
    (api.model_info, "HuggingFaceTB/SmolLM2-135M-Instruct"),
    (api.dataset_info,
     "cornell-movie-review-data/rotten_tomatoes"),
    (api.space_info, "HuggingFaceTB/SmolLM-360M-Instruct-WebGPU"),
    (api.kernel_info, "kernels-community/activation"),
    (api.bucket_info, "lerobot/robot-urdfs"),
]
for info, repo_id in calls:
    r = info(repo_id)
    sha = getattr(r, "sha", None) or "(no commit)"
    print(f"{type(r).__name__:11} {sha[:12]:12} {repo_id}")
