"""Answer 3: the cheapest flavor with at least 24 GB of GPU memory."""
from huggingface_hub import HfApi

hw = HfApi(token=False).list_jobs_hardware()
big = [h for h in hw if h.accelerator
       and int(h.accelerator.vram.split()[0]) >= 24]
best = min(big, key=lambda h: h.unit_cost_usd)
print(best.name, best.accelerator.model, best.accelerator.vram,
      f"USD {best.unit_cost_usd * 60:.2f}/h,",
      f"2 hours: USD {best.unit_cost_usd * 120:.2f}")
