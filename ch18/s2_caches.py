import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import data, hw, show

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             device_map="auto")
docs = "\n\n".join(d["text"] for d in data.handbook())
msgs = [{"role": "user", "content": docs[:8000]
         + "\n\nHow long do I have to return a tent?"}]
enc = tok.apply_chat_template(msgs, return_tensors="pt",
                              add_generation_prompt=True)
enc, n = enc.to(model.device), enc["input_ids"].shape[1]
model.generate(**enc, max_new_tokens=2)                 # warm-up
weights = torch.cuda.memory_allocated() / 2**20
rows = []


def report(name, out, p):
    """One row: class, speed, peak above the weights, same text."""
    text = tok.decode(out.sequences[0, n:], skip_special_tokens=True)
    ref = rows[0]["text"] if rows else text
    same = next((i for i, (a, b) in enumerate(zip(ref, text))
                 if a != b), len(ref))
    rows.append({"cache": name, "class": type(out.cache).__name__,
                 "tok/s": 100 / p.seconds,
                 "peak +MB": round(p.gpu_mb - weights),
                 "same text": f"{same} of {len(ref)}", "text": text})


options = {"dynamic": {},
           "offloaded": {"cache_implementation": "offloaded"},
           "fp8": {"cache_implementation": "quantized",
                   "cache_config": {"backend": "fp8"}},
           "quanto": {"cache_implementation": "quantized"}}
for name, kw in options.items():
    with hw.peak() as p:
        out = model.generate(**enc, max_new_tokens=100,
                             min_new_tokens=100, do_sample=False,
                             return_dict_in_generate=True, **kw)
    report(name, out, p)
print(f"prompt {n} tokens, 100 new tokens")
show.table([{k: v for k, v in r.items() if k != "text"}
            for r in rows], floats=1)
