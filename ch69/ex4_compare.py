"""Exercise 4: int8 entity model + int8 router against PyTorch.
(1) quality on the 600 test tickets; (2) both services under load."""
import json
import subprocess
import sys
import time

import httpx
import psutil

import lantern
from ch57.load import load_test
from ch69.ex4_onnx import read_int8
from lantern import data

test = data.tickets("test")
pt = json.loads(lantern.work("ch69/test_records.json").read_text())
q8 = read_int8([t["text"] for t in test])
named = [i for i, t in enumerate(test) if t["product"]]
with_id = [i for i, t in enumerate(test) if t["order_id"]]
for name, recs in (("PyTorch", pt), ("int8", q8)):
    acc = sum(r["intent"] == t["label"] for r, t in zip(recs, test))
    prod = sum(test[i]["product"] in recs[i]["products"] for i in named)
    ids = sum(recs[i]["orders"] == [test[i]["order_id"]]
              for i in with_id)
    print(f"{name:8} intent {acc / 600:.3f}, products {prod}/{len(named)}"
          f", order ids {ids}/{len(with_id)}")
same = sum([(e["type"], e["start"], e["end"]) for e in a["entities"]]
           == [(e["type"], e["start"], e["end"]) for e in b["entities"]]
           for a, b in zip(pt, q8))
print(f"identical entity spans on {same} of 600 tickets")

bodies = [{"texts": [t["text"]]} for t in test[:240]]
for name, target, port in (("PyTorch", "ch69.service:app", 21690),
                           ("int8", "ch69.ex4_app:app", 21692)):
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", target,
                             "--host", "127.0.0.1", "--port", str(port),
                             "--log-level", "warning"])
    url = f"http://127.0.0.1:{port}"
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited")
            try:
                if httpx.get(url + "/health").status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.25)
        for n in (1, 16):
            s = load_test(url + "/tickets", bodies, concurrency=n)
            print(f"{name:8} {n:2} clients: {s['req_per_s']:5.1f} req/s,"
                  f" p50 {s['p50_ms']:5.0f} ms, p95 {s['p95_ms']:5.0f} ms")
        tree = [psutil.Process(proc.pid)]
        tree += tree[0].children(recursive=True)
        print(f"{name:8} RAM {sum(p.memory_info().rss for p in tree) / 1e6:,.0f} MB")
    finally:
        proc.terminate()
        proc.wait(10)
