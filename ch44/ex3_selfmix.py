"""Answer to exercise 44.3: one adapter mixed with itself, 0.5 and 1.5."""
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct", dtype=torch.float32)
config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                    target_modules=["q_proj"],
                    init_lora_weights=False)
torch.manual_seed(0)
model = get_peft_model(model, config, adapter_name="one")
q = model.base_model.model.model.layers[0].self_attn.q_proj
update = q.get_delta_weight
for kind in ("linear", "cat"):
    model.add_weighted_adapter(["one", "one"], [0.5, 1.5], kind,
                               combination_type=kind)
    ratio = (update(kind).norm() / update("one").norm()).item()
    print(f"{kind:6} rank {model.peft_config[kind].r:2}: update"
          f" = {ratio:.3f} x the original")
print("predicted for linear:", round((0.5 ** 0.5 + 1.5 ** 0.5) ** 2, 3))
