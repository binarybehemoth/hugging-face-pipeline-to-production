import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct", dtype=torch.float32)
config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                    target_modules=["q_proj"],
                    init_lora_weights=False)   # random A and B
torch.manual_seed(0)
model = get_peft_model(model, config, adapter_name="one")
model.add_adapter("two", config)               # a second one
q = model.base_model.model.model.layers[0].self_attn.q_proj
update = q.get_delta_weight        # what an adapter adds: s B A

exact = 0.5 * update("one") + 0.5 * update("two")
half, pair, same = [0.5, 0.5], ["one", "two"], ["one", "one"]
for kind in ("linear", "cat", "svd"):
    opts = {"combination_type": kind}
    if kind == "svd":
        opts["svd_rank"] = 16
    model.add_weighted_adapter(pair, half, kind, **opts)
    model.add_weighted_adapter(same, half, kind + "1", **opts)
    error = (update(kind) - exact).norm() / exact.norm()
    ratio = update(kind + "1").norm() / update("one").norm()
    print(f"{kind:6} rank {model.peft_config[kind].r:2}:"
          f" error {error:.3f} | one with one: {ratio:.2f}")
