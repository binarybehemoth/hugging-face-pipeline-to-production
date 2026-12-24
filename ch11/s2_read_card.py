from huggingface_hub import HfApi, ModelCard, hf_hub_download

import lantern
from lantern import show

R = "HuggingFaceTB/SmolLM2-135M-Instruct"
path = hf_hub_download(R, "README.md", token=False,
                       cache_dir=lantern.work("ch11/cache"))
card = ModelCard.load(path)
for key, value in card.data.to_dict().items():
    print(f"{key:13} {value}")
tags = HfApi(token=False).model_info(R).tags
print("-- the Hub shows", len(tags), "tags:")
show.say(", ".join(tags))
