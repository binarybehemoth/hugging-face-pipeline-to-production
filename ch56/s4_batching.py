import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from ch56.server import local_server
from lantern import show, work

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
QUESTIONS = [
    "How do I clean a down sleeping bag?",
    "What should I check before a winter hike?",
    "How do I waterproof hiking boots?",
    "How do I pick a tent for two people?",
    "What is a good first aid kit for a day hike?",
    "How do I store a camping stove?",
    "How should I layer clothes for skiing?",
    "How do I choose trekking poles?"]


def ask(base, question):
    """One greedy request of 64 tokens: (seconds, reply, tokens)."""
    start = time.perf_counter()
    r = httpx.post(base + "/v1/chat/completions", timeout=600,
                   json={"model": MODEL, "max_tokens": 64,
                         "temperature": 0, "messages": [
                             {"role": "user", "content": question}]})
    answer = r.json()
    return (time.perf_counter() - start,
            answer["choices"][0]["message"]["content"],
            answer["usage"]["completion_tokens"])


def run(base, clients, label):
    """The eight questions, sent by `clients` threads at once."""
    ask(base, "Hello")                             # warm-up
    start = time.perf_counter()
    with ThreadPoolExecutor(clients) as pool:
        results = list(pool.map(lambda q: ask(base, q), QUESTIONS))
    wall = time.perf_counter() - start
    tokens = sum(r[2] for r in results)
    median = statistics.median(r[0] for r in results)
    print(f"{label:<22} {wall:5.1f} s {tokens / wall:5.1f} tok/s"
          f"  median {median:4.1f} s")
    return {"wall": wall, "median": median,
            "replies": [r[1] for r in results]}


log = work("ch56/cb-default.log")
try:                       # continuous batching, default sizes
    with local_server(MODEL, extra_args=["--continuous-batching"],
                      log_file=log):
        pass
except RuntimeError as error:
    print(error)
    text = log.read_text(encoding="utf-8", errors="replace")
    show.say(text[text.index("Not enough"):].splitlines()[0])

BATCHING = ["--continuous-batching",
            "--cb-max-batch-tokens", "1024"]
with local_server(MODEL) as base:
    one = run(base, 1, "default, 1 client")
    eight = run(base, 8, "default, 8 clients")
with local_server(MODEL, extra_args=BATCHING) as base:
    cb = run(base, 8, "batching, 8 clients")

same = sum(a == b for a, b in zip(one["replies"], cb["replies"]))
print(f"batched replies identical to one-at-a-time: {same} of 8")
results = {"default, 1 client": one, "default, 8 clients": eight,
           "batching, 8 clients": cb}
work("ch56/batching.json").write_text(json.dumps(results, indent=1))
