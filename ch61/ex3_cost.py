"""Exercise 3: the router demo on t4-small, with and without a sleep time."""
from huggingface_hub import HfApi

hw = {h.name: h for h in HfApi(token=False).list_spaces_hardware()}
per_hour = round(float(hw["t4-small"].unit_cost_usd) * 60, 2)
always = per_hour * 24 * 30
awake = (3 + 15 / 60) * 30            # 3 busy hours + 15 idle min
print(f"t4-small USD {per_hour}/h: never asleep USD {always:.2f}")
print(f"3 h a day + 15 min sleep time: {awake} h, USD {per_hour * awake:.2f}")
