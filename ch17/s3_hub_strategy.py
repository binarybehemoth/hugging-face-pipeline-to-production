import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
enc = tok("The tent is", return_tensors="pt")
hub = "transformers-community/contrastive-search"
for kw in ({},                        # the 2024 arguments
           {"custom_generate": hub, "trust_remote_code": False},
           {"custom_generate": hub, "trust_remote_code": True}):
    try:
        out = model.generate(**enc, max_new_tokens=30,
                             penalty_alpha=0.6, top_k=4, **kw)
        new = out[0, enc["input_ids"].shape[1]:]
        show.say(tok.decode(new, skip_special_tokens=True))
    except ValueError as e:
        print("ValueError:", show.cut(e, 54))
