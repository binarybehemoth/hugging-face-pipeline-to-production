import math

import torch
from accelerate import Accelerator
from transformers import get_scheduler

from common import loaders, new_model, score
from lantern import hw

acc = Accelerator(gradient_accumulation_steps=2)
model = new_model()
train_dl, test_dl = loaders(batch_size=16)  # 16 x 2 = 32 a step
epochs = 3
steps = epochs * math.ceil(len(train_dl) / 2)   # optimizer steps
opt = torch.optim.AdamW(model.parameters(), lr=5e-5,
                        weight_decay=0.01)
sched = get_scheduler("linear", opt,
                      num_warmup_steps=int(0.1 * steps),
                      num_training_steps=steps)
model, opt, train_dl, test_dl, sched = acc.prepare(
    model, opt, train_dl, test_dl, sched)
acc.print(f"mixed precision: {acc.mixed_precision}, batch 16 x"
          f" {acc.gradient_accumulation_steps}, {steps} steps")
updates = 0
with hw.peak() as p:
    for epoch in range(epochs):
        model.train()
        for batch in train_dl:
            with acc.accumulate(model):
                loss = model(**batch).loss
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(model.parameters(), 1.0)
                    updates += 1
                opt.step()
                sched.step()
                opt.zero_grad()
        acc.print(f"epoch {epoch + 1}: {len(train_dl)} batches,"
                  f" {updates} updates,"
                  f" lr {sched.get_last_lr()[0]:.2e}")
acc.print(f"{p.seconds:.0f} s, peak GPU {p.gpu_mb:,.0f} MB")

model.eval()
logits, labels = [], []
for batch in test_dl:
    with torch.no_grad():
        out = model(**batch).logits
    out, ref = acc.gather_for_metrics((out, batch["labels"]))
    logits.append(out.cpu())
    labels.append(ref.cpu())
s = score(logits, labels)
acc.print(f"test: accuracy {s['accuracy']:.3f},"
          f" macro-F1 {s['macro_f1']:.3f}")
