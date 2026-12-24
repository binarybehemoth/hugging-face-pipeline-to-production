import httpx

API = "https://datasets-server.huggingface.co"
ds = {"dataset": "cornell-movie-review-data/rotten_tomatoes"}

size = httpx.get(f"{API}/size", params=ds, timeout=60).json()
for s in size["size"]["splits"]:
    print(f"{s['split']:10} {s['num_rows']:>5,} rows,"
          f" {s['num_bytes_parquet_files']:>7,} bytes of Parquet")

page = httpx.get(f"{API}/rows", timeout=60, params={
    **ds, "config": "default", "split": "train",
    "offset": 4000, "length": 2}).json()
for item in page["rows"]:
    print(item["row_idx"], item["row"]["label"],
          item["row"]["text"][:50])
