import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ch52.trade import perplexity

repo = "unsloth/SmolLM2-360M-Instruct-bnb-4bit"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             device_map="auto")
qc = model.config.quantization_config       # from config.json
print(type(qc).__name__, qc.quant_method.value,
      qc.bnb_4bit_quant_type)
print("double quantization:", qc.bnb_4bit_use_double_quant,
      "| compute:", qc.bnb_4bit_compute_dtype)
print(type(model.model.layers[0].mlp.down_proj).__name__,
      f"| GPU {torch.cuda.memory_allocated() // 2**20} MB",
      f"| perplexity {perplexity(model, tok)[0]:.2f}")
