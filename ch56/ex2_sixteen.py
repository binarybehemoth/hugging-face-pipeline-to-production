"""Answer 2: sixteen clients against continuous batching with a
512-token batch budget (GPU)."""
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from ch56.server import local_server

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
QUESTIONS = [
    "How do I clean a down sleeping bag?",
    "What should I check before a winter hike?",
    "How do I waterproof hiking boots?",
    "How do I pick a tent for two people?",
    "What is a good first aid kit for a day hike?",
    "How do I store a camping stove?",
    "How should I layer clothes for skiing?",
    "How do I choose trekking poles?"] * 2


def gpu_used():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout
    return int(out.split()[0])


def ask(base, question):
    start = time.perf_counter()
    r = httpx.post(base + "/v1/chat/completions", timeout=600,
                   json={"model": MODEL, "max_tokens": 64,
                         "temperature": 0, "messages": [
                             {"role": "user", "content": question}]})
    return time.perf_counter() - start, \
        r.json()["usage"]["completion_tokens"]


before = gpu_used()
args = ["--continuous-batching", "--cb-max-batch-tokens", "512"]
with local_server(MODEL, extra_args=args) as base:
    ask(base, "Hello")
    used = gpu_used() - before
    start = time.perf_counter()
    with ThreadPoolExecutor(16) as pool:
        res = list(pool.map(lambda q: ask(base, q), QUESTIONS))
    wall = time.perf_counter() - start
tokens = sum(r[1] for r in res)
print(f"16 clients, batch budget 512: {wall:.1f} s, "
      f"{tokens / wall:.1f} tok/s, median latency "
      f"{statistics.median(r[0] for r in res):.1f} s, "
      f"GPU memory added {used} MiB")
