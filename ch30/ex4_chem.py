"""Answer 4: the six steps of 30.6 applied to a chemistry model.

Steps 2 and 3 come from the card and config.json; step 4 is the pipeline call,
which fails here, and step 5 is why that failure must not be worked around.
"""
import json

import torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import pipeline

from lantern import show

REPO = "DeepChem/ChemBERTa-5M-MLM"
card = HfApi().model_info(REPO)
cfg = json.load(open(hf_hub_download(REPO, "config.json")))
print("license", card.card_data.get("license") if card.card_data else None,
      "| pipeline_tag", card.pipeline_tag,
      "| library_name", card.library_name)
print("model_type", cfg["model_type"], "| class", cfg["architectures"][0],
      "| remote code", any(k.startswith("auto_map") for k in cfg))
print("weight files:", [s.rfilename for s in card.siblings
                        if s.rfilename.endswith((".bin", ".safetensors"))])
try:
    fill = pipeline("fill-mask", model=REPO, dtype=torch.float32, device=-1)
    print(fill("CN1C=NC2=C1C(=O)N(C)C(=O)N2" + fill.tokenizer.mask_token,
               top_k=1))
except Exception as e:  # noqa: BLE001
    show.say("%s: %s" % (type(e).__name__, str(e).split(".")[0]))
