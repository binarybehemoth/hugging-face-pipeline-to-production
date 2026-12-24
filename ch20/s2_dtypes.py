import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import hw, show, work

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
msgs = [{"role": "user", "content": "What makes a tent warm?"}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")
ids = torch.randint(100, 40000, (8, 256))    # 2,048 random tokens
n, rows, texts = 24, {}, {}
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=dtype, device_map="auto")
    x, e = ids.to(model.device), enc.to(model.device)
    with torch.no_grad():
        model(input_ids=x, logits_to_keep=1)          # warm-up
        with hw.peak() as fwd:                        # 8 x 256
            model(input_ids=x, logits_to_keep=1)
    with hw.peak() as gen:                            # 24 tokens
        out = model.generate(**e, max_new_tokens=n,
                             min_new_tokens=n, do_sample=False)
    name = str(dtype)[6:]
    texts[name] = out[0, e["input_ids"].shape[1]:].tolist()
    rows[name] = (2048 / fwd.seconds, n / gen.seconds)
    print(f"{name:8} {model.get_memory_footprint() / 2**20:5,.0f}"
          f" MB  forward {fwd.seconds * 1000:5,.0f} ms"
          f"  generate {n / gen.seconds:4.1f} tokens/s")
    del model, x, e
    hw.free()

ref, bf = texts["float32"], texts["bfloat16"]
same = next((i for i, (a, b) in enumerate(zip(ref, bf)) if a != b), n)
print(f"float16 same as float32: {texts['float16'] == ref};"
      f" bfloat16 differs at token {same}")
for name in ("float32", "bfloat16"):
    part = tok.decode(texts[name][same:]).strip()
    print(f"{name + ':':9} ...{show.cut(part, 50)}")
work("ch20/dtypes_gpu.json").write_text(json.dumps(rows))
