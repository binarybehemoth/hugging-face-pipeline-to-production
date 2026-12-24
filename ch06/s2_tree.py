from huggingface_hub import HfApi, RepoFile

R = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
api = HfApi(token=False)
for item in api.list_repo_tree(R, revision=REV):
    if not isinstance(item, RepoFile):            # a RepoFolder
        print(f"{'folder':6} {'':>11}  {item.path}/")
        continue
    store = "xet" if item.xet_hash else "git"
    print(f"{store:6} {item.size:>11,}  {item.path}")
