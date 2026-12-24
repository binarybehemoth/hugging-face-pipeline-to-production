"""Exercise 2: batch limits 4, 16 and 64 on the GPU, 16 clients."""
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
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@contextmanager
def service(target, port, env):
    cmd = [sys.executable, "-m", "uvicorn", target, "--host",
           "127.0.0.1", "--port", str(port), "--log-level", "warning"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                            env=os.environ | env)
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


print("device", DEVICE)
for limit in (4, 16, 64):
    env = {"ROUTER_DEVICE": DEVICE, "MAX_BATCH": str(limit)}
    with service("ex2_app:batched", 21577, env) as base:
        s = load_test(base + "/route", TICKETS, concurrency=16)
        b = httpx.get(base + "/stats").json()
        print(f"MAX_BATCH {limit:2}: {s['req_per_s']:6.1f} req/s,"
              f" p50 {s['p50_ms']:4.0f} ms, p95 {s['p95_ms']:4.0f} ms,"
              f" mean batch {b['mean']}, max {b['max']}")
