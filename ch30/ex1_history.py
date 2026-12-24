"""Answer 1: what a shorter history does to the error and to the band."""
import torch
from chronos import BaseChronosPipeline

from ch30.series import mae, shop_series
from lantern import show

pipe = BaseChronosPipeline.from_pretrained(
    "amazon/chronos-bolt-tiny", device_map="cpu", dtype=torch.float32)
_, daily = shop_series()
past, truth = daily[:-28], daily[-28:]
rows = []
for n in (365, 120, 60, 30, 14):
    q, _ = pipe.predict_quantiles(
        torch.tensor(past[-n:], dtype=torch.float32),
        prediction_length=28, quantile_levels=[0.1, 0.5, 0.9])
    low, mid, high = q[0].numpy().T
    rows.append({"history": n, "MAE": mae(mid, truth),
                 "band width": float((high - low).mean()),
                 "in band": float(((truth >= low) & (truth <= high)).mean())})
show.table(rows, floats=2)
