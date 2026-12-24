import torch
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, set_seed)

from lantern import data, hw, show

name = "distilbert/distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(name)
set_seed(0)
model = AutoModelForSequenceClassification.from_pretrained(
    name, num_labels=8).to(hw.device())
before = {n: p.detach().clone()
          for n, p in model.named_parameters()}
opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
model.train()
rows, losses = data.tickets("train")[:320], []
for i in range(0, 320, 32):
    batch = tok([r["text"] for r in rows[i:i + 32]],
                padding=True, return_tensors="pt")
    batch["labels"] = torch.tensor(
        [data.LABELS.index(r["label"]) for r in rows[i:i + 32]])
    loss = model(**batch.to(model.device)).loss
    loss.backward()
    opt.step()
    opt.zero_grad()
    losses.append(f"{loss.item():.2f}")
print("losses:", " ".join(losses))
params, table = dict(model.named_parameters()), []
for group in ("embeddings", "transformer", "classifier"):
    names = [n for n in params if group in n]
    d = [params[n].detach() - before[n] for n in names]
    size = sum(x.numel() for x in d)
    changed = sum(int((x != 0).sum()) for x in d) / size
    moved = (sum(x.pow(2).sum() for x in d) /
             sum(before[n].pow(2).sum() for n in names)) ** 0.5
    table.append([group, f"{size:,}", f"{changed:.3%}",
                  f"{moved:.3%}"])
show.table(table, headers=["group", "numbers", "changed",
                           "moved"], align="lrrr")
w = "distilbert.transformer.layer.5.attention.q_lin.weight"
s = torch.linalg.svdvals(params[w].detach() - before[w])
share = [(s[:k] ** 2).sum() / (s ** 2).sum() for k in (1, 8, 64)]
print("q_lin change in layer 5: 1, 8, 64 directions hold",
      ", ".join(f"{x:.0%}" for x in share))
