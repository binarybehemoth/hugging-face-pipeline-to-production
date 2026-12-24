"""Exercise 1: DPO's sigmoid loss from the implicit reward margin."""
import torch
import torch.nn.functional as F

beta = 0.1
for margin in (0.0, 0.08, 0.15, 1.0, 5.0):
    loss = -F.logsigmoid(torch.tensor(margin)).item()
    gap = margin / beta          # nats of log-ratio difference
    print(f"margin {margin:4.2f} -> loss {loss:.3f}"
          f" (log-ratio gap {gap:.1f} nats at beta {beta})")
