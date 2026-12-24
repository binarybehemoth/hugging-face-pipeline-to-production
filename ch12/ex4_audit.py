from huggingface_hub import HfApi

from lantern import show

PICKLE = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")


def audit(repo_id, api=HfApi(token=False)):
    info = api.model_info(repo_id, securityStatus=True)
    names = [s.rfilename for s in info.siblings]
    status = info.security_repo_status or {}
    return {"repo": repo_id.split("/")[1],
            "safetensors": any(n.endswith(".safetensors")
                               for n in names),
            "pickles": sum(n.endswith(PICKLE) for n in names),
            "py": sum(n.endswith(".py") for n in names),
            "auto_map": "auto_map" in (info.config or {}),
            "scanned": status.get("scansDone"),
            "flagged": len(status.get("filesWithIssues", []))}


show.table([audit(r) for r in (
    "HuggingFaceTB/SmolLM2-135M-Instruct", "openai-community/gpt2",
    "microsoft/Florence-2-base", "mcpotato/42-eicar-street")])
