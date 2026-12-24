from huggingface_hub import HfApi

repos = ["HuggingFaceTB/SmolLM2-360M-Instruct",
         "stable-diffusion-v1-5/stable-diffusion-v1-5",
         "nvidia/segformer-b0-finetuned-ade-512-512",
         "google/gemma-3-270m",
         "meta-llama/Llama-3.2-1B-Instruct",
         "black-forest-labs/FLUX.1-dev"]
api = HfApi(token=False)
for repo in repos:
    info = api.model_info(repo, expand=["cardData", "gated"])
    card = info.card_data
    gated = info.gated or "no"
    print(f"{card.license:22} {gated:7} {repo.split('/')[1]}")
    if card.get("license_name"):
        print(" " * 8, "license_name:", card["license_name"])
