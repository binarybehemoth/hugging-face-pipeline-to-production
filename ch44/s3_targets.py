import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

name = "HuggingFaceTB/SmolLM2-135M-Instruct"
def load():
    return AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float32)

for targets in (None, "all-linear"):
    config = LoraConfig(task_type="CAUSAL_LM", r=16,
                        lora_alpha=32, target_modules=targets)
    model = get_peft_model(load(), config)
    chosen = sorted(model.peft_config["default"].target_modules)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"{targets!s:10} {trainable:>9,} trainable"
          f" ({trainable / total:.2%}):")
    print("  ", ", ".join(chosen))
q = model.base_model.model.model.layers[0].self_attn.q_proj
print(type(q).__name__, "from", type(q).__module__)
print(q.lora_A["default"], q.lora_B["default"], sep="\n")
