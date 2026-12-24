import os
import subprocess
import sys
import time
from contextlib import contextmanager

import httpx
import torch

from ch57.load import load_test
from lantern import data

TICKETS = [{"text": t["text"]} for t in data.tickets("test")[:384]]


@contextmanager
def service(app, port, device):
    """`uvicorn s6_service:<app>` in a process of its own."""
    cmd = [sys.executable, "-m", "uvicorn", f"s6_service:{app}",
           "--host", "127.0.0.1", "--port", str(port),
           "--log-level", "warning"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                            env=os.environ | {"ROUTER_DEVICE": device})
    base = f"http://127.0.0.1:{port}"
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"{app} exited")
            try:
                if httpx.get(base + "/docs").status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.25)
        yield base
    finally:
        proc.terminate()
        proc.wait(10)


devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
print(f"{len(TICKETS)} test tickets per run")
for device in devices:
    labels = {}
    for app, port in (("naive", 21575), ("batched", 21576)):
        with service(app, port, device) as base:
            for n in (16, 1):
                s = load_test(base + "/route", TICKETS, concurrency=n)
                who = "clients" if n > 1 else "client "
                print(f"{device:4} {app:7} {n:2} {who}"
                      f" {s['req_per_s']:6.1f} req/s"
                      f"  p50 {s['p50_ms']:4.0f} ms"
                      f"  p95 {s['p95_ms']:4.0f} ms")
                if n > 1:
                    labels[app] = [r["label"] for r in s["replies"]]
                if n > 1 and app == "batched":
                    b = httpx.get(base + "/stats").json()
                    print(f"     {b['batches']} batches, mean size"
                          f" {b['mean']}, max {b['max']}")
    same = sum(a == b for a, b in zip(labels["naive"],
                                      labels["batched"]))
    print(f"{device:4} same labels: {same} of {len(TICKETS)}")
