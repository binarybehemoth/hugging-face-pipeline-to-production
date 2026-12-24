"""Exercise 2: a batch_size parameter; one call of 32 against 32."""
import time
from typing import Any

from transformers import pipeline

from ch38.router import ensure_router
from lantern import data


class BatchHandler:
    def __init__(self, path: str = ""):
        self.clf = pipeline("text-classification", model=path)

    def __call__(self, data: dict[str, Any]) -> list:
        texts = data["inputs"]
        texts = [texts] if isinstance(texts, str) else texts
        params = data.get("parameters") or {}
        k = int(params.get("top_k", 1))
        bs = int(params.get("batch_size", 1))
        results = self.clf(texts, top_k=k, truncation=True,
                           batch_size=bs)
        return [[{"label": r["label"],
                  "score": round(r["score"], 4)} for r in result]
                for result in results]


handler = BatchHandler(path=str(ensure_router()))
texts = [t["text"] for t in data.tickets("test")[:32]]
handler({"inputs": texts[:4]})                 # warm-up
t = time.perf_counter()
singles = [handler({"inputs": x})[0] for x in texts]
one_by_one = time.perf_counter() - t
for bs in (8, 32):
    t = time.perf_counter()
    batched = handler({"inputs": texts,
                       "parameters": {"batch_size": bs}})
    took = time.perf_counter() - t
    same = all(a[0]["label"] == b[0]["label"]
               for a, b in zip(singles, batched))
    print(f"batch_size={bs:2}: {took * 1000:.0f} ms for 32,"
          f" {took * 1000 / 32:.1f} ms a ticket, same labels: {same}")
print(f"32 single calls: {one_by_one * 1000:.0f} ms,"
      f" {one_by_one * 1000 / 32:.1f} ms a ticket")
