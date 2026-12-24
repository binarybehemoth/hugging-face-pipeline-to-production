import json

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from ch44.lora import (MODEL_ID, replies, style_report,
                       test_chats, train_adapter)
from lantern import data, hw, show

hw.cap_gpu_memory()                # raise instead of spilling
with hw.peak() as p:
    path = train_adapter()         # work/ch44/lora-360m
state = json.loads((path / "trainer_state.json").read_text())
losses = [h["loss"] for h in state["log_history"] if "loss" in h]
print(f"{state['global_step']} steps in {p.seconds:.0f} s,"
      f" peak GPU {p.gpu_mb:,.0f} MB")
print("loss every 25 steps:", *(f"{x:.2f}" for x in losses))

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = "<|endoftext|>"
base = AutoModelForCausalLM.from_pretrained(MODEL_ID,
                                            device_map="auto")
model = PeftModel.from_pretrained(base, path)
print(f"{model.device}, base weights {model.dtype}")
prompts, refs = test_chats()       # the 100 test conversations
after = replies(model, tok, prompts)
with model.disable_adapter():
    before = replies(model, tok, prompts)
b, a = style_report(before, refs), style_report(after, refs)
show.table([[k, b[k], a[k]] for k in b], floats=2,
           headers=["on 100 test chats", "before", "after"])
for i in (0, 1):
    print(f"-- test chat {i}; the reference cites",
          data.source_tag(refs[i]))
    for label, texts in (("before", before), ("after", after)):
        text = show.safe(texts[i]).replace("\n", " | ")
        show.say(f"{label}: {text}")
