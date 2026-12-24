"""Exercise 4: the assistant trained for one epoch, into its own
folder, scored like the two-epoch run of 46.7.3. GPU, about 8 min."""
import json

from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern
from ch44.lora import replies, style_report, test_chats
from ch46.assistant import train_assistant
from lantern import hw, show

hw.cap_gpu_memory()
with hw.peak() as p:
    folder = train_assistant(epochs=1,
                             out_dir=lantern.work("ch46/ex4"))
state = json.loads((folder.parent / "assistant-adapter"
                    / "trainer_state.json").read_text())
logs = state["log_history"]
print(f"{state['global_step']} steps, {p}")
print("eval loss:", [round(h["eval_loss"], 3)
                     for h in logs if "eval_loss" in h])
tok = AutoTokenizer.from_pretrained(folder)
model = AutoModelForCausalLM.from_pretrained(folder,
                                             device_map="auto")
prompts, refs = test_chats()
show.kv(style_report(replies(model, tok, prompts), refs))
