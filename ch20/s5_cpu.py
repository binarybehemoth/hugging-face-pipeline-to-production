import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import hw, work

msgs = [{"role": "user", "content": "What makes a tent warm?"}]
cases = [("HuggingFaceTB/SmolLM2-135M-Instruct", torch.float32),
         ("HuggingFaceTB/SmolLM2-135M-Instruct", torch.bfloat16),
         ("HuggingFaceTB/SmolLM2-360M-Instruct", torch.float32),
         ("HuggingFaceTB/SmolLM2-360M-Instruct", torch.bfloat16),
         ("HuggingFaceTB/SmolLM2-360M-Instruct", torch.float16)]
print(hw.describe(), "| threads:", torch.get_num_threads())
n, rows, ids = 24, {}, torch.randint(100, 40000, (1, 128))
for repo, dtype in cases:
    tok = AutoTokenizer.from_pretrained(repo)
    with hw.peak() as load:
        model = AutoModelForCausalLM.from_pretrained(repo,
                                                     dtype=dtype)
    enc = tok.apply_chat_template(msgs, return_tensors="pt",
                                  add_generation_prompt=True)
    model.generate(**enc, max_new_tokens=2, do_sample=False)
    with torch.no_grad(), hw.peak() as fwd:   # 128 tokens at once
        model(input_ids=ids, logits_to_keep=1)
    with hw.peak() as gen:                    # one at a time
        model.generate(**enc, max_new_tokens=n, min_new_tokens=n,
                       do_sample=False)
    name = f"{repo.split('-')[1]} {str(dtype)[6:]}"
    rows[name] = {"forward": 128 / fwd.seconds,
                  "generate": n / gen.seconds}
    print(f"{name:14} RAM +{load.ram_mb:5,.0f} MB  forward"
          f" {fwd.seconds * 1000:5,.0f} ms"
          f"  {n / gen.seconds:4.1f} tok/s")
    del model
work("ch20/cpu.json").write_text(json.dumps(rows))
