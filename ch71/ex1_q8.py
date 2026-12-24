"""Answer to exercise 1: Q8_0 beside Q4_K_M (size, speed, style)."""
import statistics
import time

from openai import OpenAI

import lantern
from ch44.lora import test_chats
from ch51.judge import style_and_content
from ch53.gguf import convert, quantize
from ch57.llama import llama_server

merged = lantern.work("ch71/merged-1.7b")
bf16 = lantern.work("ch71/ex1-bf16.gguf")
q8 = lantern.work("ch71/lantern-1.7b-q8_0.gguf")
if not q8.exists():
    convert(merged, bf16, outtype="bf16",
            model_name="Lantern Assistant 1.7B")
    t = time.perf_counter()
    quantize(bf16, q8, "Q8_0")
    print(f"Q8_0 quantized in {time.perf_counter() - t:.0f} s")
    bf16.unlink()
prompts, refs = test_chats()
args = {"model": "lantern", "temperature": 0, "max_tokens": 96}
for path in (lantern.work("ch71/lantern-1.7b-q4_k_m.gguf"), q8):
    with llama_server(path, port=21714) as base:
        client = OpenAI(base_url=base + "/v1", api_key="none")
        texts, speed = [], []
        for messages in prompts:
            r = client.chat.completions.create(messages=messages,
                                               **args)
            texts.append(r.choices[0].message.content.strip())
            speed.append(r.model_extra["timings"]
                         ["predicted_per_second"])
    s = style_and_content(texts, refs)
    print(f"{path.name:26} {path.stat().st_size / 2**20:6.0f} MiB"
          f" {statistics.median(speed):4.0f} tok/s style"
          f" {s['style_ok']:.2f} refused {s['refused']:.2f}"
          f" F1 {s['token_f1']:.2f}")
