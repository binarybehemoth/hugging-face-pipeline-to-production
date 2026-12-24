import json
import subprocess
import sys
import time

import httpx
import psutil

import lantern
from ch57.load import load_test
from lantern import data

log = lantern.work("ch69/service-log.jsonl")
log.unlink(missing_ok=True)
url = "http://127.0.0.1:21690"
proc = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "ch69.service:app",
     "--host", "127.0.0.1", "--port", "21690",
     "--log-level", "warning"])
try:
    while True:                     # models load before serving
        if proc.poll() is not None:
            raise RuntimeError("the service exited")
        try:
            if httpx.get(url + "/health").status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.25)
    one = ["You charged me twice for ll48238. Refund one?"]
    reply = httpx.post(url + "/tickets", json={"texts": one})
    r = reply.json()[0]
    print(r["intent"], r["p"], "person:", r["needs_person"],
          "orders:", r["orders"], "products:", r["products"])
    tickets = data.tickets("test")[:240]
    bodies = [{"texts": [t["text"]]} for t in tickets]
    replies = {}
    for n in (1, 16):
        s = load_test(url + "/tickets", bodies, concurrency=n)
        replies[n] = s["replies"]
        who = "client: " if n == 1 else "clients:"
        print(f"{n:2} {who} {s['req_per_s']:5.1f} requests/s,"
              f" p50 {s['p50_ms']:4.0f} ms,"
              f" p95 {s['p95_ms']:4.0f} ms, errors {s['errors']}")
    same = sum(a == b for a, b in zip(replies[1], replies[16]))
    print(f"same records at 1 and 16 clients: {same} of 240")
    tree = [psutil.Process(proc.pid)]
    tree += tree[0].children(recursive=True)  # Windows: launcher
    mb = sum(p.memory_info().rss for p in tree) / 1e6
    print(f"service: {mb:,.0f} MB of RAM")
    first = log.read_text().splitlines()[0]
    print("log:", json.loads(first)["text"])
finally:
    proc.terminate()                # stop the server, always
    proc.wait(10)
print("stopped:", proc.poll() is not None)
