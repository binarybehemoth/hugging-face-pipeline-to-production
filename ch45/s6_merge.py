import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern
from ch45.qlora import MODEL_ID, ensure_qlora
from lantern import hw, show

out = lantern.work("ch45/merged-1.7b")
with hw.peak() as p:
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(base, ensure_qlora())
    merged = model.merge_and_unload()     # W + (alpha/r) B A
    merged.save_pretrained(out)
AutoTokenizer.from_pretrained(MODEL_ID).save_pretrained(out)
print(type(merged).__name__, merged.dtype, merged.device, "|", p)
for f in sorted(out.glob("*.safetensors")):
    print(f.name, show.size(f.stat().st_size))
