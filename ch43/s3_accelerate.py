import torch
from accelerate import Accelerator
from transformers import get_scheduler

import lantern
from common import loaders, new_model, score
from lantern import hw, show

acc = Accelerator()
model = new_model()
train_dl, test_dl = loaders(batch_size=32)
epochs = 3
steps = epochs * len(train_dl)
opt = torch.optim.AdamW(model.parameters(), lr=5e-5,
                        weight_decay=0.01)
sched = get_scheduler("linear", opt,
                      num_warmup_steps=int(0.1 * steps),
                      num_training_steps=steps)
model, opt, train_dl, test_dl, sched = acc.prepare(
    model, opt, train_dl, test_dl, sched)
show.say(", ".join(type(x).__name__
                   for x in (model, opt, train_dl, sched)))
with hw.peak() as p:
    for epoch in range(epochs):
        model.train()
        for batch in train_dl:
            loss = model(**batch).loss
            acc.backward(loss)
            acc.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
acc.print(f"{steps} steps on {acc.device}: {p.seconds:.0f} s,"
          f" peak GPU {p.gpu_mb:,.0f} MB")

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
acc.wait_for_everyone()
if acc.is_main_process:
    folder = lantern.work("ch43/router-accelerate")
    acc.unwrap_model(model).save_pretrained(folder)
    print(sorted(f.name for f in folder.iterdir()))
