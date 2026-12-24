import shutil

import torch
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
from transformers import get_scheduler

import lantern
from common import loaders, new_model

run = lantern.work("ch43/logged")
shutil.rmtree(run / "logs", ignore_errors=True)  # a fresh log
acc = Accelerator(
    log_with="tensorboard",
    project_config=ProjectConfiguration(
        project_dir=str(run), logging_dir=str(run / "logs")))
config = {"lr": 5e-5, "batch_size": 32, "epochs": 3}
acc.init_trackers("ch43-router", config=config)
model = new_model()
train_dl, _ = loaders(batch_size=config["batch_size"])
steps = config["epochs"] * len(train_dl)
opt = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                        weight_decay=0.01)
sched = get_scheduler("linear", opt,
                      num_warmup_steps=int(0.1 * steps),
                      num_training_steps=steps)
model, opt, train_dl, sched = acc.prepare(model, opt, train_dl,
                                          sched)
step = 0
for epoch in range(config["epochs"]):
    model.train()
    for batch in train_dl:
        loss = model(**batch).loss
        acc.backward(loss)
        acc.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        step += 1
        if step % 10 == 0:
            acc.log({"loss": loss.item(),
                     "lr": sched.get_last_lr()[0]}, step=step)
acc.end_training()
logs = run / "logs" / "ch43-router"
print(f"{step} steps; logs/{logs.name}:",
      len(list(logs.rglob("events.out.tfevents.*"))),
      "event files,", len(list(logs.rglob("hparams.yml"))),
      "hparams.yml")
