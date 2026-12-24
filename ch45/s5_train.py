import json

from peft import PeftModel

import lantern
from ch44.lora import replies, style_report, test_chats
from ch45.qlora import load_4bit, train_qlora
from lantern import data, hw, show

hw.cap_gpu_memory()                 # raise instead of spilling
path = lantern.work("ch45/qlora-1.7b")
if not (path / "run.json").exists():
    train_qlora(path)               # about 14 minutes, once
    hw.free()                       # drop the training model
run = json.loads((path / "run.json").read_text())
state = json.loads((path / "trainer_state.json").read_text())
losses = [h["loss"] for h in state["log_history"] if "loss" in h]
mb = (path / "adapter_model.safetensors").stat().st_size / 1e6
print(f"{state['global_step']} steps of 4 chats in"
      f" {run['seconds']:.0f} s, peak GPU"
      f" {run['peak_gpu_mb']:,.0f} MB; adapter {mb:.1f} MB")
print("loss every 25 steps:", *(f"{x:.2f}" for x in losses))

model, tok = load_4bit()            # NF4 base on the GPU
model = PeftModel.from_pretrained(model, path)
prompts, refs = test_chats()        # the 100 test conversations
after = replies(model, tok, prompts)
with model.disable_adapter():
    before = replies(model, tok, prompts)
b, a = style_report(before, refs), style_report(after, refs)
show.table([[k, b[k], a[k]] for k in b], floats=2,
           headers=["on 100 test chats", "4-bit base", "+ QLoRA"])
for i in (0, 1, 2):                 # three replies after tuning
    text = show.safe(after[i]).replace("\n", " | ")
    tag = data.source_tag(refs[i])
    show.say(f"chat {i}, reference {tag}: {text}")
