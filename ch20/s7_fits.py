"""What fits in 4 GB, measured (section 20.7; companion file, not
printed). Each case runs in its own process: weights on the GPU, peak
memory for the returns-policy prompt (hb-002) + 64 greedy tokens,
tokens per second, then the peak and time of one 2,048-token prefill.
Writes work/ch20/fits.json and prints a table. Run with the GPU:
about 5 minutes on a GTX 1650 (no memory cap here, so that a run that
overflows shows up as a slow prefill)."""
import json
import subprocess
import sys

from lantern import show, work

CASES = [("HuggingFaceTB/SmolLM2-135M-Instruct", "bf16"),
         ("HuggingFaceTB/SmolLM2-360M-Instruct", "bf16"),
         ("Qwen/Qwen3-0.6B", "bf16"),
         ("Qwen/Qwen3-0.6B", "nf4"),
         ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "nf4"),
         ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "nf4-fp32"),
         ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "bf16-auto")]

CHILD = r'''
import json, sys, time
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)
from lantern import data, hw
repo, mode = sys.argv[1], sys.argv[2]
MB = 2**20
free0 = hw.gpu_free_mb()
tok = AutoTokenizer.from_pretrained(repo)
kw = {"device_map": "auto"}
if mode.startswith("nf4"):
    compute = torch.float32 if mode == "nf4-fp32" else torch.bfloat16
    kw["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute)
    if mode == "nf4-fp32":
        kw["dtype"] = torch.float32
with hw.peak() as load:
    m = AutoModelForCausalLM.from_pretrained(repo, **kw)
weights = torch.cuda.memory_allocated() / MB
dmap = getattr(m, "hf_device_map", None) or {"": 0}
where = sorted({str(v) for v in dmap.values()})
think = ({"enable_thinking": False}
         if "enable_thinking" in (tok.chat_template or "") else {})
ask = "How many days do I have to return an item? One sentence."
doc = data.handbook()[1]["text"] + "\n\n" + ask
enc = tok.apply_chat_template([{"role": "user", "content": doc}],
                              add_generation_prompt=True,
                              return_tensors="pt", **think).to(m.device)
m.generate(**enc, max_new_tokens=2, do_sample=False)
with hw.peak() as gen:
    out = m.generate(**enc, max_new_tokens=64, min_new_tokens=64,
                     do_sample=False)
reply = tok.decode(out[0, enc["input_ids"].shape[1]:],
                   skip_special_tokens=True)
text = "\n\n".join(d["text"] for d in data.handbook())
ids = tok(text, add_special_tokens=False,
          return_tensors="pt")["input_ids"][:, :2048].to(m.device)
with torch.no_grad(), hw.peak() as pre:
    m(input_ids=ids, logits_to_keep=1)
print("JSON", json.dumps({
    "repo": repo, "mode": mode, "free_before_mb": round(free0),
    "load_s": round(load.seconds, 1), "weights_mb": round(weights),
    "footprint_mb": round(m.get_memory_footprint() / MB),
    "devices": where, "prompt": enc["input_ids"].shape[1],
    "peak_short_mb": round(gen.gpu_mb),
    "tokens_per_s": round(64 / gen.seconds, 1),
    "peak_long_mb": round(pre.gpu_mb),
    "long_s": round(pre.seconds, 1), "reply": reply[:80]}))
'''

rows = []
for repo, mode in CASES:
    p = subprocess.run([sys.executable, "-c", CHILD, repo, mode],
                       capture_output=True, text=True, timeout=400)
    line = [x for x in p.stdout.splitlines() if x.startswith("JSON")]
    if not line:
        print(repo, mode, "FAILED:", p.stderr.strip()[-300:])
        continue
    r = json.loads(line[0][5:])
    rows.append(r)
    print(r)
work("ch20/fits.json").write_text(json.dumps(rows, indent=1))
show.table([{"model": r["repo"].split("/")[1][:16], "mode": r["mode"],
             "GPU MB": r["weights_mb"], "short": r["peak_short_mb"],
             "2,048": r["peak_long_mb"], "s": r["long_s"],
             "tok/s": r["tokens_per_s"]} for r in rows], floats=1)
