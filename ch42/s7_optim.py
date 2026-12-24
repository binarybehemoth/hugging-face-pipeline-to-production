import bitsandbytes as bnb
import torch
from transformers import AutoModelForSequenceClassification
from transformers.optimization import Adafactor

from lantern import hw, show

hw.cap_gpu_memory()                            # 42.2
ids = torch.randint(1000, 20000, (32, 128), device="cuda")
labels = torch.randint(0, 8, (32,), device="cuda")
optimizers = {
    "SGD": lambda p: torch.optim.SGD(p, lr=1e-3),
    "AdamW": lambda p: torch.optim.AdamW(p, lr=1e-5),
    "AdamW, fused": lambda p: torch.optim.AdamW(p, lr=1e-5,
                                                fused=True),
    "AdamW8bit (bnb)": lambda p: bnb.optim.AdamW8bit(p, lr=1e-5),
    "Adafactor": lambda p: Adafactor(
        p, lr=1e-5, relative_step=False, scale_parameter=False)}

def train_step(model, opt):
    opt.zero_grad()
    model(input_ids=ids, labels=labels).loss.backward()
    opt.step()

results = []
for name, make in optimizers.items():
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert/distilbert-base-uncased", num_labels=8)
    opt = make(model.to("cuda").parameters())
    train_step(model, opt)                  # creates the state
    with hw.peak() as p:
        for _ in range(3):
            train_step(model, opt)
    state = sum(t.nbytes for s in opt.state.values()
                for t in s.values() if torch.is_tensor(t))
    results.append({"optimizer": name, "state MB": state / 2**20,
                    "peak MB": p.gpu_mb,
                    "ms a step": p.seconds / 3 * 1000})
    del model, opt
    hw.free()
show.table(results, floats=0)
