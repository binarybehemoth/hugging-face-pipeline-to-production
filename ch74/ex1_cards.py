from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

api = HfApi(token=False)
for repo in ("HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
             "HuggingFaceTB/SmolLM2-360M-Instruct",
             "your-name/ticket-router"):
    try:
        info = api.model_info(repo, expand=["cardData", "gated"])
    except RepositoryNotFoundError as e:
        print(repo.split("/")[1], "->", type(e).__name__)
        continue
    card = info.card_data or {}
    print(repo.split("/")[1], "| license", card.get("license"),
          "| base", card.get("base_model"),
          "| relation", card.get("base_model_relation"),
          "| gated", info.gated)
