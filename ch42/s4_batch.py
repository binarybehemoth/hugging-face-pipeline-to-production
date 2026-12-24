import json

import torch
from transformers import AutoModelForSequenceClassification

import lantern
from lantern import hw, show

cap = hw.cap_gpu_memory()                      # 42.2
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert/distilbert-base-uncased", num_labels=8).to("cuda")
opt = torch.optim.AdamW(model.parameters(), lr=1e-5)

def measure(rows, seq, accum=1, steps=3):
    ids = torch.randint(1000, 20000, (rows, seq), device="cuda")
    y = torch.randint(0, 8, (rows,), device="cuda")
    row = {"tokens": seq, "batch": rows, "accum": accum}
    try:
        with hw.peak() as p:
            for _ in range(steps):
                for _ in range(accum):
                    loss = model(input_ids=ids, labels=y).loss
                    (loss / accum).backward()
                opt.step()
                opt.zero_grad()
        ms = p.seconds / steps * 1000
        row.update({"peak MB": round(p.gpu_mb),
                    "ms/step": round(ms),
                    "ex/s": rows * accum / ms * 1000})
    except torch.OutOfMemoryError:
        row.update({"peak MB": "OOM", "ms/step": "", "ex/s": ""})
    hw.free()
    return row

measure(8, 128, steps=1)                       # warm-up
runs = [measure(r, 128) for r in (8, 16, 32, 48, 64)]
runs += [measure(r, 256) for r in (8, 16, 24, 32)]
runs += [measure(16, 128, accum=4), measure(8, 128, accum=8)]
show.table(runs, align="rrrrrr", floats=1)
lantern.work("ch42/batch.json").write_text(
    json.dumps({"cap": cap, "runs": runs}))
