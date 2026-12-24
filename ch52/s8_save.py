import json

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

import lantern
from ch52.trade import perplexity

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
nf4 = BitsAndBytesConfig(load_in_4bit=True,
                         bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(
    repo, device_map="auto", quantization_config=nf4)
tok = AutoTokenizer.from_pretrained(repo)
out = lantern.work("ch52/smollm2-360m-nf4")
model.save_pretrained(out)
tok.save_pretrained(out)
for name in ("model.safetensors", "config.json"):
    print(f"{name:18} {(out / name).stat().st_size:>12,} bytes")
saved = json.loads((out / "config.json").read_text())
for key, value in saved["quantization_config"].items():
    if key.startswith(("quant_method", "bnb_4bit")):
        print(f"  {key}: {value}")

del model                                   # load the folder back
again = AutoModelForCausalLM.from_pretrained(out,
                                             device_map="auto")
print(type(again.model.layers[0].mlp.down_proj).__name__,
      f"| perplexity {perplexity(again, tok)[0]:.2f}")
