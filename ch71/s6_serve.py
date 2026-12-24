import json
import statistics
import subprocess
import time

from openai import OpenAI

import lantern
from ch44.lora import test_chats
from ch51.judge import style_and_content
from ch57.llama import llama_server
from lantern import data, show


def gpu_used_mib():          # the driver's count, Vulkan included
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                          "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0])


gguf = lantern.work("ch71/lantern-1.7b-q4_k_m.gguf")
prompts, refs = test_chats()
args = {"model": "lantern", "temperature": 0, "max_tokens": 96}
before, start = gpu_used_mib(), time.perf_counter()
with llama_server(gguf, port=21711) as base:   # -ngl 99 -c 4096
    up = time.perf_counter() - start
    used = gpu_used_mib() - before
    client = OpenAI(base_url=base + "/v1", api_key="none")
    texts, speed, start = [], [], time.perf_counter()
    for chat in prompts:
        r = client.chat.completions.create(messages=chat, **args)
        texts.append(r.choices[0].message.content.strip())
        timings = r.model_extra["timings"]    # llama.cpp's extra
        speed.append(timings["predicted_per_second"])
    seconds = time.perf_counter() - start
print(f"up in {up:.0f} s; GPU memory +{used:,} MiB (nvidia-smi)")
print(f"100 chats in {seconds:.0f} s; median"
      f" {statistics.median(speed):.0f} tokens/s per reply")
s = style_and_content(texts, refs)
keys = ("style_ok", "tag_right", "token_f1", "refused", "words")
show.kv({k: round(s[k], 2) for k in keys})
nf4 = json.loads(lantern.work("ch71/eval.json").read_text())
pairs = list(zip(nf4["tuned 1.7B"], texts))      # saved in 71.4
was = [g for n, g in pairs if n == data.REFUSAL]
print(f"same as NF4: {sum(n == g for n, g in pairs)} of 100;"
      f" NF4 refused {len(was)}, GGUF said e.g.:")
show.say(show.safe(was[1]), indent="  ")
