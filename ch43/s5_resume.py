import shutil
import sys
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import (DataLoaderConfiguration,
                              ProjectConfiguration)
from transformers import get_scheduler

import lantern
from common import loaders, new_model, score
from lantern import show


def parts(acc):
    """Model, optimizer, loaders and schedule of s3, prepared."""
    model = new_model()
    train_dl, test_dl = loaders(batch_size=32)
    steps = 3 * len(train_dl)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5,
                            weight_decay=0.01)
    sched = get_scheduler("linear", opt,
                          num_warmup_steps=int(0.1 * steps),
                          num_training_steps=steps)
    return acc.prepare(model, opt, train_dl, test_dl, sched)


def one_epoch(acc, model, opt, sched, train_dl):
    """The training loop of s3, for one epoch."""
    model.train()
    for batch in train_dl:
        acc.backward(model(**batch).loss)
        acc.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()


stop_after = int(sys.argv[1]) if len(sys.argv) > 1 else 3
run = lantern.work("ch43/run")
saved = sorted(run.glob("checkpoints/checkpoint_*"),
               key=lambda p: int(p.name.split("_")[1]))
done = int(saved[-1].name.split("_")[1]) + 1 if saved else 0
acc = Accelerator(
    project_config=ProjectConfiguration(
        project_dir=str(run), automatic_checkpoint_naming=True,
        total_limit=2, iteration=done),
    dataloader_config=DataLoaderConfiguration(
        use_seedable_sampler=True))
model, opt, train_dl, test_dl, sched = parts(acc)
if done:
    acc.load_state()                  # the newest checkpoint_N
    acc.print(f"resumed from {saved[-1].name}")
else:
    acc.print("no checkpoint: starting at epoch 1")
for epoch in range(done, min(stop_after, 3)):
    train_dl.set_epoch(epoch)         # same order after a restart
    one_epoch(acc, model, opt, sched, train_dl)
    folder = Path(acc.save_state())
    acc.print(f"epoch {epoch + 1}: saved {folder.name}")
    if epoch == 0:
        sizes = {f.name: show.size(f.stat().st_size)
                 for f in sorted(folder.iterdir())}
        show.say(str(sizes), indent="  ")

if stop_after >= 3:
    model.eval()
    logits, labels = [], []
    for batch in test_dl:
        with torch.no_grad():
            out = model(**batch).logits
        out, ref = acc.gather_for_metrics((out, batch["labels"]))
        logits.append(out.cpu())
        labels.append(ref.cpu())
    s = score(logits, labels)
    kept = sorted(p.name for p in run.glob("checkpoints/*"))
    acc.print(f"test: accuracy {s['accuracy']:.3f}, macro-F1"
              f" {s['macro_f1']:.3f}")
    acc.print(f"deleting {', '.join(kept)}")
    shutil.rmtree(run / "checkpoints")
