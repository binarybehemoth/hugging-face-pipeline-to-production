import copy
import shutil
import statistics
import time

import torch
import torch.nn.utils.prune as prune
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

import lantern
from ch38.router import ensure_router
from lantern import data, show

tok = AutoTokenizer.from_pretrained(ensure_router())
dense = AutoModelForSequenceClassification.from_pretrained(
    ensure_router(), dtype=torch.float32).eval()
tickets = data.tickets("test")
gold = torch.tensor([data.LABELS.index(t["label"])
                     for t in tickets])
batches = [tok([t["text"] for t in tickets[i:i + 100]],
               padding=True, truncation=True, max_length=128,
               return_tensors="pt")
           for i in range(0, len(tickets), 100)]
one = tok("where is my order LL-48213? it was due on friday",
          return_tensors="pt")


@torch.no_grad()
def accuracy(model):
    pred = torch.cat([model(**b).logits.argmax(-1)
                      for b in batches])
    return (pred == gold).float().mean().item()


def linears(model):
    """The 36 weight matrices of the six transformer layers."""
    return [(m, "weight") for name, m in model.named_modules()
            if isinstance(m, torch.nn.Linear)
            and "transformer" in name]


def zeros(model):
    w = [m.weight for m, _ in linears(model)]
    zero = sum(int((x == 0).sum()) for x in w)
    return zero / sum(x.numel() for x in w)


def file_mb(model):
    folder = lantern.work("ch55/pruned")
    model.save_pretrained(folder)
    size = (folder / "model.safetensors").stat().st_size / 1e6
    shutil.rmtree(folder)
    return size


pruned = {}
for amount in (0.0, 0.3, 0.5, 0.7, 0.9):
    model = copy.deepcopy(dense)
    weights = linears(model)                 # 42.5M of 67.0M
    if amount:
        prune.global_unstructured(
            weights, pruning_method=prune.L1Unstructured,
            amount=amount)                   # smallest |w| first
        for module, name in weights:
            prune.remove(module, name)       # bake the mask in
    pruned[f"{amount:.0%} zeros"] = model
model = copy.deepcopy(dense)
for name, module in model.named_modules():
    if name.endswith("ffn.lin1"):            # first FFN matrix
        prune.ln_structured(module, "weight", amount=0.5,
                            n=2, dim=0)  # half the rows, by norm
        prune.remove(module, "weight")
pruned["half FFN rows"] = model

times = {k: [] for k in pruned}
with torch.no_grad():
    for n in range(45):                # interleaved; 5 warm up
        for k, m in pruned.items():
            t0 = time.perf_counter()
            m(**one)
            if n >= 5:
                times[k].append(time.perf_counter() - t0)
show.table([[k, f"{zeros(m):.1%}", f"{accuracy(m):.3f}",
             f"{1000 * statistics.median(times[k]):.1f}",
             f"{file_mb(m):.1f}"] for k, m in pruned.items()],
           headers=["variant", "zeros", "acc", "ms", "MB"])
