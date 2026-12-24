"""Answer 4: the Chapter 46 adapter as a LoRA GGUF, served on the
official Q8_0 base with --lora, against the merged assistant's Q8_0
file and the base alone (20 test chats, greedy, 96 tokens)."""
import os
import subprocess
import sys
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_download, snapshot_download

import lantern
from ch44.lora import test_chats
from ch51.judge import style_and_content
from ch53.gguf import ensure_gguf, served
from lantern import show
from lantern.hw import Timer

base_dir = snapshot_download("HuggingFaceTB/SmolLM2-360M-Instruct",
                             allow_patterns=["*.json", "*.txt",
                                             "*.safetensors"])
adapter = lantern.work("ch46/assistant-adapter")
lora = lantern.work("ch53/lantern-lora-f16.gguf")
conv = Path(os.environ["LLAMA_CPP_DIR"]) / "convert_lora_to_gguf.py"
with Timer() as t:
    subprocess.run([sys.executable, str(conv), "--base", base_dir,
                    "--outfile", str(lora), "--outtype", "f16",
                    str(adapter)], check=True, capture_output=True)
print(f"{lora.name}: {lora.stat().st_size / 1e6:.1f} MB in",
      f"{t.seconds:.0f} s")
base = hf_hub_download("HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
                       "smollm2-360m-instruct-q8_0.gguf")
prompts, refs = test_chats()
runs = [("base + --lora", base, ("--lora", str(lora))),
        ("merged Q8_0", ensure_gguf("Q8_0"), ()),
        ("base alone", base, ())]
for name, path, args in runs:
    with served(path, port=21533, args=args) as url:
        out = [httpx.post(url + "/v1/chat/completions", timeout=120,
                          json={"messages": m, "temperature": 0,
                                "max_tokens": 96}).json()
               ["choices"][0]["message"]["content"].strip()
               for m in prompts[:20]]
        if args:
            print(httpx.get(url + "/lora-adapters").json()[0]["scale"])
    s = style_and_content(out, refs[:20])
    print(f"{name}: style {s['style_ok']:.2f}, tag at end",
          f"{s['source_tag']:.2f}, words {s['words']:.1f}")
    for reply in out[:2]:
        print("  ", show.cut(reply.replace("\n", " | "), 62))
