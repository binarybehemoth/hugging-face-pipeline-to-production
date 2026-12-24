from huggingface_hub import HfApi

api = HfApi(token=False)
info = api.model_info("google/gemma-3-270m", securityStatus=True)
print("gated:", info.gated, "| license:", info.card_data.license)
names = [s.rfilename for s in info.siblings]
print(len(names), "files | pickle:",
      [n for n in names if n.endswith((".bin", ".pt", ".pkl"))],
      "| code:", [n for n in names if n.endswith(".py")])
print("scans:", info.security_repo_status)
