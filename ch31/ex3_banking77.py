import httpx

API = "https://datasets-server.huggingface.co"
params = {"dataset": "PolyAI/banking77"}
size = httpx.get(f"{API}/size", params=params, timeout=60).json()
print("rows:", size["size"]["dataset"]["num_rows"])
for s in size["size"]["splits"]:
    print(f"  {s['split']:5} {s['num_rows']:>6,}")
stats = httpx.get(f"{API}/statistics", timeout=60,
                  params={**params, "config": "default",
                          "split": "train"}).json()
label = next(c for c in stats["statistics"]
             if c["column_name"] == "label")
print("classes:", label["column_statistics"]["n_unique"])
