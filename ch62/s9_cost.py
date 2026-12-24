"""What a timeout caps on four flavors (anonymous call)."""
from huggingface_hub import HfApi

api = HfApi(token=False)                # anonymous on purpose
hw = {h.name: h for h in api.list_jobs_hardware()}
print(len(hw), "flavors   GPU          USD/h  45-min cap")
for name in ("cpu-basic", "t4-small", "a10g-small", "h200"):
    acc, usd = hw[name].accelerator, hw[name].unit_cost_usd
    gpu = f"{acc.model} {acc.vram}" if acc else "none"
    print(f"{name:12} {gpu:12} {usd * 60:5.2f} {usd * 45:8.2f}")
