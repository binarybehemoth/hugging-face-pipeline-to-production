"""30.2: a checkpoint that is a Transformers model but not a general one."""
import numpy as np
import torch
from transformers import PatchTSTForPrediction

from ch30.series import last_season, mae, shop_series
from lantern import show

MODEL = "ibm-granite/granite-timeseries-patchtst"
model = PatchTSTForPrediction.from_pretrained(MODEL).eval()
cfg = model.config
print("channels", cfg.num_input_channels, "| context",
      cfg.context_length, "| prediction", cfg.prediction_length)
hourly, _ = shop_series()
past, truth = hourly[:512], hourly[512:]
seven = np.stack([past * (1 + 0.1 * k) for k in range(7)], -1)
x = torch.tensor(seven, dtype=torch.float32).unsqueeze(0)
with torch.no_grad():
    out = model(past_values=x)
print("returns", list(out.keys()),
      tuple(out.prediction_outputs.shape))
print("MAE: model %.2f | same hour last week %.2f"
      % (mae(out.prediction_outputs[0, :, 0].numpy(), truth),
         mae(last_season(past, 96, 168), truth)))
try:
    model(past_values=x[:, :, :1])
except ValueError as e:
    show.say("one channel -> ValueError: " + str(e))
