"""Figure for 18.2.1: time per token against prompt length, with and
without the key-value cache (SmolLM2-360M-Instruct, bfloat16, GPU,
12 new tokens, greedy). Measures, saves work/ch18/cache_cost.json,
prints the table and draws images/charts/ch18-cache-cost.png.
Run with the GPU: about 75 s on a GTX 1650."""
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ch18.measure import Clock
from lantern import data, hw, plots, show, work

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto")
docs = "\n\n".join(d["text"] for d in data.handbook())
weights = torch.cuda.memory_allocated() / 2**20     # MB before


def timed(enc, use_cache):
    """First-token ms, ms per later step, MB above the weights."""
    clock = Clock()
    with hw.peak() as p:
        t0 = time.perf_counter()
        model.generate(**enc, max_new_tokens=12, do_sample=False,
                       min_new_tokens=12, use_cache=use_cache,
                       stopping_criteria=[clock])
    t = clock.times
    step = (t[-1] - t[0]) / (len(t) - 1)
    return (t[0] - t0) * 1000, step * 1000, p.gpu_mb - weights


rows = []
for chars in (0, 2000, 4000, 6000, 8000):
    msgs = [{"role": "user", "content": docs[:chars]
             + "\n\nHow long do I have to return a tent?"}]
    enc = tok.apply_chat_template(msgs, return_tensors="pt",
                                  add_generation_prompt=True)
    enc = enc.to(model.device)
    if not rows:
        timed(enc, True)                            # warm-up
    first, on, mb_on = timed(enc, use_cache=True)
    _, off, mb_off = timed(enc, use_cache=False)
    rows.append({"prompt": enc["input_ids"].shape[1],
                 "first ms": round(first), "cache ms": round(on),
                 "no-cache ms": round(off),
                 "peak +MB": f"{mb_on:.0f} / {mb_off:.0f}"})
print(hw.describe())
show.table(rows)
work("ch18/cache_cost.json").write_text(json.dumps(rows))

x = [r["prompt"] for r in rows]
plots.style()
fig, ax = plots.fig(height=2.4)
plots.lines(ax, x, {
    "first token (prefill)": [r["first ms"] for r in rows],
    "each later token, no cache": [r["no-cache ms"] for r in rows],
    "each later token, cache": [r["cache ms"] for r in rows],
}, labels="legend")
ax.set_xlabel("prompt length (tokens)")
ax.set_ylabel("milliseconds")
ax.set_xlim(0, 2200)
ax.set_ylim(0, 2000)
plots.save(fig, 18, "cache-cost")
