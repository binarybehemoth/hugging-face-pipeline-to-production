"""Answer to exercise 44.2: LoRA on the MLP layers only, r=16."""
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

name = "HuggingFaceTB/SmolLM2-135M-Instruct"
def load():
    return AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float32)

for targets in (None, ["gate_proj", "up_proj", "down_proj"],
                "all-linear"):
    config = LoraConfig(task_type="CAUSAL_LM", r=16,
                        lora_alpha=32, target_modules=targets)
    model = get_peft_model(load(), config)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"{targets!s:40} {trainable:>9,} ({trainable / total:.2%})")
