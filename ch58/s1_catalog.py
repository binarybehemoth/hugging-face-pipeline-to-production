import httpx

from lantern import show

URL = "https://router.huggingface.co/v1/models"
MODEL = "openai/gpt-oss-120b"
models = httpx.get(URL, timeout=30).json()["data"]
entry = next(m for m in models if m["id"] == MODEL)
rows = [{"provider": p["provider"],
         "in": p["pricing"]["input"],
         "out": p["pricing"]["output"],
         "tok/s": p["throughput"],
         "weights": p.get("quantization") or "-"}
        for p in entry["providers"]]
rows.sort(key=lambda r: (r["out"], r["in"]))
print(len(models), "models;", len(rows), "providers serve", MODEL)
show.table(rows[:4], floats=3)
print("output prices: USD", rows[0]["out"], "to", rows[-1]["out"])
