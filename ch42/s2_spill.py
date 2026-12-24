import torch
from transformers import AutoModelForSequenceClassification

from lantern import hw

free, total = torch.cuda.mem_get_info()      # before any tensor
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert/distilbert-base-uncased", num_labels=8).to("cuda")
opt = torch.optim.AdamW(model.parameters(), lr=1e-5)

def step(rows, seq=512):
    ids = torch.randint(1000, 20000, (rows, seq), device="cuda")
    labels = torch.zeros(rows, dtype=torch.long, device="cuda")
    with hw.peak() as p:
        model(input_ids=ids, labels=labels).loss.backward()
        opt.step()
        opt.zero_grad()
    print(f"{rows:3} x {seq}: peak {p.gpu_mb:6,.0f} MB,"
          f" {p.seconds:5.1f} s a step")

for rows in (8, 8, 16, 32):
    step(rows)
fraction = (free - 150 * 2**20) / total
torch.cuda.set_per_process_memory_fraction(fraction)
hw.free()
try:
    step(32)
except torch.OutOfMemoryError as e:
    print(" 32 x 512:", type(e).__name__, str(e).split(". ")[1])
