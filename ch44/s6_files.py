import torch
from peft import AutoPeftModelForCausalLM, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from ch44.lora import MODEL_ID, ensure_adapter

path = ensure_adapter()                # work/ch44/lora-360m
for f in sorted(path.iterdir()):
    print(f"{f.name:26} {f.stat().st_size:>11,} bytes")
one = AutoPeftModelForCausalLM.from_pretrained(path)
two = AutoModelForCausalLM.from_pretrained(path)
print(type(one).__name__, one.dtype, "|", type(two).__name__,
      two.active_adapters())
base = AutoModelForCausalLM.from_pretrained(MODEL_ID,
                                            dtype=torch.float32)
model = PeftModel.from_pretrained(base, path)
print("PeftModel, trainable:",
      model.get_nb_trainable_parameters()[0])

tok = AutoTokenizer.from_pretrained(MODEL_ID)
batch = tok("Where is my order LL-48213?", return_tensors="pt")
with torch.no_grad():
    tuned = model(**batch).logits
    with model.disable_adapter():
        plain = model(**batch).logits
    merged = model.merge_and_unload()
    after = merged(**batch).logits
n = sum(p.numel() for p in merged.parameters())
print("merged:", type(merged).__name__, f"{n:,} parameters")
print(f"adapter vs base: {(tuned - plain).abs().max():.2f}")
print(f"merged vs adapter: {(after - tuned).abs().max():.1e}")
