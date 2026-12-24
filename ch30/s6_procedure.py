"""30.6: what a repository says about itself before you load anything."""
import json

from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
for repo in ("amazon/chronos-bolt-tiny",
             "biohub/esm2_t6_8M_UR50D"):
    card = api.model_info(repo)
    cfg = json.load(open(hf_hub_download(repo, "config.json")))
    print(repo)
    print("  license %s | pipeline_tag %s"
          % (card.card_data.get("license"), card.pipeline_tag))
    print("  library_name %s | model_type %s"
          % (card.library_name, cfg.get("model_type")))
    print("  class %s | remote code %s"
          % (cfg.get("architectures", ["?"])[0],
             any(k.startswith("auto_map") for k in cfg)))
