"""Exercise 1: the assistant with 12 of its 32 layers on the GPU."""
import subprocess

from ch53.gguf import ensure_gguf
from ch57.llama import llama_server
from ch57.load import load_test

QUESTIONS = [
    "How do I clean a down sleeping bag?",
    "What should I check before a winter hike?",
    "How do I waterproof hiking boots?",
    "How do I pick a tent for two people?",
    "What is a good first aid kit for a day hike?",
    "How do I store a camping stove?",
    "How should I layer clothes for skiing?",
    "How do I choose trekking poles?"]
bodies = [{"model": "lantern", "max_tokens": 64, "temperature": 0,
           "messages": [{"role": "user", "content": q}]}
          for q in QUESTIONS]


def gpu_used():
    """MiB in use on the GPU, as nvidia-smi reports it."""
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return int(r.stdout.split()[0])


before = gpu_used()
for layers in (99, 12):
    with llama_server(ensure_gguf(), gpu_layers=layers) as base:
        added = gpu_used() - before
        speeds = []
        for n in (1, 8):
            s = load_test(base + "/v1/chat/completions", bodies,
                          concurrency=n)
            tokens = sum(r["usage"]["completion_tokens"]
                         for r in s["replies"])
            speeds.append(tokens / s["wall_s"])
        print(f"-ngl {layers:2}: GPU +{added} MiB,"
              f" {speeds[0]:.0f} / {speeds[1]:.0f} tok/s")
