import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

from lantern import show

name = "HuggingFaceTB/SmolLM2-135M-Instruct"
model = AutoModelForCausalLM.from_pretrained(name,
                                             dtype=torch.float32)
model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM"))
model.print_healthcheck(sink=show.say)

model.requires_grad_(False)       # a mistake: freezes LoRA too
report = model.healthcheck()      # the same facts, as a dict
show.say(f"is_ready: {report['is_ready']}; findings: "
         + ", ".join(f["code"] for f in report["findings"]))
