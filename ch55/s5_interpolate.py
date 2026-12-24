import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern
from ch44.lora import replies, style_report, test_chats
from ch46.assistant import ensure_assistant
from lantern import show

lantern.hw.cap_gpu_memory()
MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
prompts, refs = test_chats()                 # the 100 test chats
planet = [[{"role": "user",
            "content": "Which planet is closest to the Sun?"}]]
base = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float32).state_dict()
tuned = AutoModelForCausalLM.from_pretrained(
    ensure_assistant(), dtype=torch.float32).state_dict()
model = AutoModelForCausalLM.from_pretrained(MODEL,
                                             device_map="auto")
for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
    model.load_state_dict({k: (1 - lam) * base[k] + lam * tuned[k]
                           for k in base})   # copied as bfloat16
    style = style_report(replies(model, tok, prompts), refs)
    answer = replies(model, tok, planet, max_new_tokens=32)[0]
    print(f"lam {lam:.2f}: style {style['house style']:.2f} |",
          show.cut(show.safe(answer.replace("\n", " ")), 40))
