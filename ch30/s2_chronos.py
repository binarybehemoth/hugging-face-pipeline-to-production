"""30.2: zero-shot forecasting of the shop's two series with Chronos-Bolt."""
import json

import torch
from chronos import BaseChronosPipeline

import lantern
from ch30.series import last_season, mae, shop_series
from lantern import show

pipe = BaseChronosPipeline.from_pretrained(
    "amazon/chronos-bolt-tiny", device_map="cpu",
    dtype=torch.float32)
print(type(pipe).__name__, "wraps", type(pipe.model).__name__)
print("emits", pipe.model_prediction_length, "steps at a time")
hourly, daily = shop_series()
rows, chart = [], {}
for name, s, h, season in (("tickets/hour", hourly, 96, 168),
                           ("orders/day", daily, 28, 7)):
    past, truth = s[:-h], s[-h:]
    q, _ = pipe.predict_quantiles(
        torch.tensor(past, dtype=torch.float32),
        prediction_length=h, quantile_levels=[0.1, 0.5, 0.9])
    low, mid, high = q[0].numpy().T
    base = last_season(past, h, season)
    inside = ((truth >= low) & (truth <= high)).mean()
    rows.append({"series": name, "steps": h,
                 "model MAE": mae(mid, truth),
                 "season MAE": mae(base, truth),
                 "in band": float(inside)})
    chart[name] = {"history": past[-42:].tolist(), "truth": truth.tolist(),
                   "low": low.tolist(), "mid": mid.tolist(),
                   "high": high.tolist()}
show.table(rows, floats=2)
lantern.work("ch30/forecast.json").write_text(json.dumps(chart))
