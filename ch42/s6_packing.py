"""42.6: one epoch of the first 208 handbook passages with
SmolLM2-135M-Instruct in float32, four batch layouts, in a plain loop
(GPU, about two minutes on the book's machine)."""
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForLanguageModeling,
                          DataCollatorWithFlattening)

from lantern import data, hw

print(f"cap: {hw.cap_gpu_memory():,.0f} MB")
repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
tok.pad_token = "<|endoftext|>"          # not the EOS (40.6)
rows = [tok(p["text"] + tok.eos_token, truncation=True,
            max_length=256)["input_ids"]
        for p in data.passages()[:208]]
stream = [t for r in rows for t in r]
blocks = [stream[i:i + 256]
          for i in range(0, len(stream) - 255, 256)]
padded = DataCollatorForLanguageModeling(tok, mlm=False)
flat = DataCollatorWithFlattening()

def pairs(examples):
    return [examples[i:i + 2] for i in range(0, len(examples), 2)]

def up_to(examples, budget=512):     # whole texts, <= budget tokens
    groups, current = [], []
    for x in examples:
        if current and sum(map(len, current)) + len(x) > budget:
            groups.append(current)
            current = []
        current.append(x)
    return groups + [current]

def epoch(name, batches, collate):
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=torch.float32).to("cuda")
    model.config.use_cache = False         # what the Trainer sets
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    tokens = 0
    with hw.peak() as p:
        for chunk in batches:
            batch = collate([{"input_ids": x} for x in chunk])
            batch = {k: v.to("cuda") for k, v in batch.items()}
            model(**batch).loss.backward()
            opt.step()
            opt.zero_grad()
            tokens += batch["input_ids"].numel()
    print(f"{name:16} {len(batches):3} steps {tokens:6,} tokens"
          f" {p.seconds:5.1f} s {p.gpu_mb:6,.0f} MB")
    del model, opt
    hw.free()

print(f"{len(rows)} passages, {len(stream):,} tokens")
epoch("padded, 2", pairs(rows), padded)
epoch("flattened, 2", pairs(rows), flat)
epoch("flattened, <=512", up_to(rows), flat)
epoch("blocks, 2 x 256", pairs(blocks), padded)
