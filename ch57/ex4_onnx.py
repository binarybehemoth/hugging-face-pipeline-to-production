"""Exercise 4: the router on ONNX Runtime (int8) inside both services,
on the CPU, against the PyTorch services of 57.6.2."""
import os
import subprocess
import sys
import time
from contextlib import contextmanager

import httpx

from ch57.load import load_test
from lantern import data

TICKETS = [{"text": t["text"]} for t in data.tickets("test")[:384]]
GOLD = [t["label"] for t in data.tickets("test")[:384]]


@contextmanager
def service(target, port):
    cmd = [sys.executable, "-m", "uvicorn", target, "--host",
           "127.0.0.1", "--port", str(port), "--log-level", "warning"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                            env=os.environ | {"ROUTER_DEVICE": "cpu"})
    base = f"http://127.0.0.1:{port}"
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"{target} exited")
            try:
                if httpx.get(base + "/docs").status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.25)
        yield base
    finally:
        proc.terminate()
        proc.wait(10)


labels = {}
for target in ("s6_service:naive", "ex4_app:naive",
               "s6_service:batched", "ex4_app:batched"):
    with service(target, 21579) as base:
        for n in (16, 1):
            s = load_test(base + "/route", TICKETS, concurrency=n)
            print(f"{target:19} {n:2} clients {s['req_per_s']:6.1f}"
                  f" req/s, p50 {s['p50_ms']:4.0f} ms,"
                  f" p95 {s['p95_ms']:4.0f} ms")
            if n == 16:
                labels[target] = [r["label"] for r in s["replies"]]
for target, got in labels.items():
    right = sum(g == p for g, p in zip(GOLD, got))
    print(f"{target:19} accuracy {right / len(GOLD):.3f}")
same = sum(a == b for a, b in zip(labels["s6_service:naive"],
                                  labels["ex4_app:naive"]))
print("ONNX int8 vs PyTorch float32, same labels:", same, "of 384")
