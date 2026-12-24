import torch
from torch.nn.utils import clip_grad_norm_
from transformers import get_scheduler

from common import loaders, new_model, score
from lantern import hw

device = hw.device()                     # "cuda", "mps" or "cpu"
model = new_model().to(device)
train_dl, test_dl = loaders(batch_size=32)
epochs = 3
steps = epochs * len(train_dl)           # 3 x 63 = 189
opt = torch.optim.AdamW(model.parameters(), lr=5e-5,
                        weight_decay=0.01)
sched = get_scheduler("linear", opt,
                      num_warmup_steps=int(0.1 * steps),
                      num_training_steps=steps)
with hw.peak() as p:
    for epoch in range(epochs):
        model.train()
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
print(f"{steps} steps on {device}: {p.seconds:.0f} s,"
      f" peak GPU {p.gpu_mb:,.0f} MB")

model.eval()
logits, labels = [], []
with torch.no_grad():
    for batch in test_dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits.append(model(**batch).logits.cpu())
        labels.append(batch["labels"].cpu())
s = score(logits, labels)
print(f"test: accuracy {s['accuracy']:.3f},"
      f" macro-F1 {s['macro_f1']:.3f}")
