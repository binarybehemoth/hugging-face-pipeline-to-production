"""Exercise 3 (answers): interpolation weights between 0.5 and 0.75,
house style on the 100 test chats and five general questions."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern
from ch44.lora import replies, style_report, test_chats
from ch46.assistant import ensure_assistant
from lantern import show

lantern.hw.cap_gpu_memory()
MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
prompts, refs = test_chats()
general = ["Which planet is closest to the Sun?", "What is 12 times 7?",
           "How do you say 'thank you' in Spanish?",
           "Name the three primary colors.",
           "Write one sentence about the Moon."]
asks = [[{"role": "user", "content": q}] for q in general]
base = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float32).state_dict()
tuned = AutoModelForCausalLM.from_pretrained(
    ensure_assistant(), dtype=torch.float32).state_dict()
model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto")
for lam in (0.55, 0.6, 0.65, 0.7):
    model.load_state_dict({k: (1 - lam) * base[k] + lam * tuned[k]
                           for k in base})
    style = style_report(replies(model, tok, prompts), refs)
    print(f"lam {lam:.2f}: house style {style['house style']:.2f}")
    for answer in replies(model, tok, asks, max_new_tokens=40):
        print("   ", show.cut(show.safe(answer.replace("\n", " ")), 60))
