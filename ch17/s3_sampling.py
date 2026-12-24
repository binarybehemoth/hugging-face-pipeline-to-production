import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          set_seed)

from lantern import hw, show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
msgs = [{"role": "user", "content":
         "Write one sentence that sells a two-person tent."}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")
n = enc["input_ids"].shape[1]
model.generate(**enc, max_new_tokens=2)    # warm-up, not timed
for kw in ({}, {"num_beams": 4}, {"temperature": 0.2},
           {"temperature": 1.5}, {"temperature": 1.5, "top_k": 5},
           {"temperature": 1.5, "min_p": 0.1},
           {"temperature": 1.5, "top_k": 0},
           {"temperature": 0.7, "top_p": 0.9}):
    set_seed(0)
    with hw.Timer() as t:
        out = model.generate(**enc, max_new_tokens=40,
                             do_sample="temperature" in kw, **kw)
    text = tok.decode(out[0, n:], skip_special_tokens=True)
    text = show.safe(text)
    label = " ".join(f"{k}={v}" for k, v in kw.items())
    label = label.replace("temperature", "T") or "greedy"
    print(f"{label:15} {t.seconds:3.1f}", show.cut(text, 45))
try:
    model.generate(**enc, max_new_tokens=5, do_sample=True,
                   temperature=0.0)
except ValueError as e:
    print("T=0.0: ValueError:", show.cut(e, 46))
