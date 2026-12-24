from huggingface_hub import HfApi

from lantern import show

PERMISSIVE = {"apache-2.0", "mit", "bsd-3-clause"}
FREE_MB = 2600        # free GPU memory, measured on a busy day
HEADROOM = 1.2        # weights + 20% for activations and cache

found = HfApi(token=False).list_models(
    pipeline_tag="text-generation", gated=False,
    filter=["transformers", "safetensors", "conversational"],
    num_parameters="min:0.1B,max:2B", sort="downloads",
    limit=40, expand=["safetensors", "cardData", "downloads"])
rows, seen = [], 0
for m in found:
    seen += 1
    license = (m.card_data or {}).get("license")
    if m.safetensors is None or license not in PERMISSIVE:
        continue
    params = sum(m.safetensors.parameters.values())
    mb = params * 2 / 2**20          # 16-bit weights
    if params < 100e6 or mb * HEADROOM > FREE_MB:
        continue
    rows.append({"model": m.id, "params": show.num(params),
                 "MB": round(mb), "license": license})
show.table(rows[:6])
print(len(rows), "of", seen, "pass")
