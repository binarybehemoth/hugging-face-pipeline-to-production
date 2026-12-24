from huggingface_hub import HfApi

flavors = HfApi(token=False).list_jobs_hardware()
print(len(flavors), "flavors, each a", type(flavors[0]).__name__)
shown = ("cpu-basic", "t4-small", "l4x1", "a10g-small",
         "a100-large", "h200")
for f in sorted(flavors, key=lambda f: f.unit_cost_usd):
    if f.name in shown:
        vram = f.accelerator.vram if f.accelerator else "none"
        print(f"{f.name:10} {f.cpu:7} {f.ram:7} GPU {vram:7}"
              f" USD {f.unit_cost_usd * 60:5.2f} an hour")
