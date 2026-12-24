import time

import torch
import transformers
from transformers import pipeline

from lantern import hw, show

print("transformers", transformers.__version__)
print(hw.describe())
dtype = "auto" if torch.cuda.is_available() else torch.float32

clf = pipeline(
    "text-classification",
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english")
scores = clf(["The tent arrived two days early. Perfect.",
              "The zipper broke on the first night."])
print([(s["label"], round(s["score"], 4)) for s in scores])

chat = pipeline("text-generation",
                model="HuggingFaceTB/SmolLM2-135M-Instruct",
                dtype=dtype)
ask = [{"role": "user", "content":
        "Name two things to pack for a cold night in a tent."}]
start = time.perf_counter()
out = chat(ask, max_new_tokens=40, do_sample=False)
sec = time.perf_counter() - start
reply = out[0]["generated_text"][-1]["content"]
n = len(chat.tokenizer(reply)["input_ids"])
print(chat.device, chat.model.dtype, f"{n / sec:.1f} tokens/s")
show.say(show.safe(reply))
ok = len(scores) == 2 and len(reply) > 0
print("smoke test passed" if ok else "smoke test FAILED")
