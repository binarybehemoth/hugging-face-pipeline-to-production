from huggingface_hub import HfApi

REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"   # pinned

api = HfApi(token=False)
files = api.get_paths_info(
    REPO, ["model.safetensors", "config.json"], revision=REV)
for f in files:
    kind, digest = (("lfs sha256", f.lfs.sha256) if f.lfs
                    else ("git blob", f.blob_id))
    print(f"{f.path:18}{f.size:>12,}  {kind} {digest[:16]}")

r = api.verify_repo_checksums(REPO, revision=REV)
print(f"cache: checked {r.checked_count}, missing"
      f" {len(r.missing_paths)}, mismatches {len(r.mismatches)}")
