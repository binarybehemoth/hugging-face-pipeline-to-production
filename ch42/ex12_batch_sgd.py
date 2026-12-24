"""Answers 1 and 2 (GPU): largest DistilBERT batch at 512 tokens under the cap; SGD in the anatomy walk."""
import torch
from transformers import AutoModelForSequenceClassification
from lantern import hw

print(f"cap: {hw.cap_gpu_memory():,.0f} MB")
repo = "distilbert/distilbert-base-uncased"
model = AutoModelForSequenceClassification.from_pretrained(repo, num_labels=8).to("cuda")
opt = torch.optim.AdamW(model.parameters(), lr=1e-5)

def fits(rows, seq=512):
    ids = torch.randint(1000, 20000, (rows, seq), device="cuda")
    y = torch.randint(0, 8, (rows,), device="cuda")
    try:
        with hw.peak() as p:
            for _ in range(2):
                model(input_ids=ids, labels=y).loss.backward()
                opt.step()
                opt.zero_grad()
        return f"peak {p.gpu_mb:,.0f} MB, {p.seconds / 2 * 1000:,.0f} ms a step"
    except torch.OutOfMemoryError:
        return "OutOfMemoryError"
    finally:
        hw.free()

fits(4)
for rows in (8, 10, 12, 14, 16):
    print(f"{rows:3} x 512: {fits(rows)}")
del model, opt
hw.free()

# Answer 2: the anatomy walk with SGD (no momentum)
model = AutoModelForSequenceClassification.from_pretrained(repo).to("cuda").train()
mb = lambda: f"{torch.cuda.memory_allocated() / 2**20:6,.0f} MB"
opt = torch.optim.SGD(model.parameters(), lr=1e-3)
ids = torch.randint(1000, 20000, (32, 128), device="cuda")
print(f"SGD: weights {mb()}")
loss = model(input_ids=ids, labels=torch.zeros_like(ids[:, 0])).loss
print(f"  forward     {mb()}")
loss.backward()
del loss
print(f"  backward    {mb()}")
opt.step()
print(f"  SGD step    {mb()}   state: {len(opt.state)} entries")
