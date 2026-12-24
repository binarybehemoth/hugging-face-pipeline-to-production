import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import hw

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(
    repo, dtype=torch.float32, device_map="auto")
msgs = [{"role": "user", "content": "Name three useful knots."}]
enc = tok.apply_chat_template(msgs, return_tensors="pt",
                              add_generation_prompt=True)
enc = enc.to(model.device)
model.generate(**enc, max_new_tokens=2)                 # warm-up

static = {"cache_implementation": "static"}
for name, kw in [("dynamic cache", {}),
                 ("static, disable_compile",
                  {**static, "disable_compile": True}),
                 ("static, compiled", static)]:
    try:
        with hw.peak() as p:
            model.generate(**enc, max_new_tokens=40, **kw,
                           min_new_tokens=40, do_sample=False)
        print(f"{name:24} {40 / p.seconds:5.1f} tokens/s")
    except Exception as e:
        print(f"{name:24} {type(e).__name__}, {p.seconds:.0f} s")
        print(" ", str(e).split(".")[0])
