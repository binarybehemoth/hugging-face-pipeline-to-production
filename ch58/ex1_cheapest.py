import datetime

import httpx

from lantern import show

URL = "https://router.huggingface.co/v1/models"
WANTED = ["openai/gpt-oss-120b", "meta-llama/Llama-3.1-8B-Instruct"]
models = {m["id"]: m for m in httpx.get(URL, timeout=30).json()["data"]}
print("catalog read on", datetime.date.today().isoformat())
for model_id in WANTED:
    providers = sorted(models[model_id]["providers"],
                       key=lambda p: p["pricing"]["output"])
    rows = [{"provider": p["provider"],
             "in": p["pricing"]["input"],
             "out": p["pricing"]["output"],
             "tok/s": p["throughput"]} for p in providers[:3]]
    show.rule(model_id)
    show.table(rows, floats=3)
