import re
import subprocess
import threading
import time

from ch53.gguf import ensure_gguf
from ch57.llama import llama_server
from ch57.load import load_test
from lantern import data

AVG = re.compile(r"Power Samples.*?Avg\s*:\s*([\d.]+) W", re.S)


def smi(*args):
    return subprocess.run(["nvidia-smi", *args], text=True,
                          capture_output=True).stdout.strip()


def watts_during(job):
    """Run job() while reading the card's power every second."""
    seen, done = [], threading.Event()

    def sample():
        while not done.wait(1.0):
            report = smi("-q", "-d", "POWER")
            seen.append(float(AVG.search(report)[1]))

    thread = threading.Thread(target=sample)
    thread.start()
    result = job()
    done.set()
    thread.join()
    return result, sum(seen[2:]) / len(seen[2:])  # skip ramp-up


print("power.draw:", smi("--query-gpu=power.draw",
                         "--format=csv,noheader"))
_, idle = watts_during(lambda: time.sleep(8))
print(f"idle, desktop only: {idle:.1f} W")
bodies = [{"model": "lantern", "max_tokens": 96, "temperature": 0,
           "messages": c["messages"][:2]}   # system + question
          for c in data.chats("test")]
with llama_server(ensure_gguf(), port=21670) as base:
    url = base + "/v1/chat/completions"
    for n in (1, 8):
        s, w = watts_during(
            lambda: load_test(url, bodies, concurrency=n))
        use = [r["usage"] for r in s["replies"]]
        out = sum(u["completion_tokens"] for u in use)
        tok_s = out / s["wall_s"]
        print(f"{n} client(s): {tok_s:.0f} tok/s at {w:.1f} W"
              f" = {w / tok_s:.2f} J a token")
ins = sum(u["prompt_tokens"] for u in use) / len(use)
print(f"a reply: {out / len(use):.0f} tokens out, {ins:.0f} in")
