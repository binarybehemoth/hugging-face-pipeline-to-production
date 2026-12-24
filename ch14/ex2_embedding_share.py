import torch
from transformers import AutoModelForCausalLM

for repo in ["HuggingFaceTB/SmolLM2-135M-Instruct",
             "HuggingFaceTB/SmolLM2-360M-Instruct", "Qwen/Qwen3-0.6B"]:
    model = AutoModelForCausalLM.from_pretrained(repo)
    total = model.num_parameters()
    emb = model.get_input_embeddings().weight.numel()
    print(f"{repo.split('/')[1]:22} {total / 1e6:6.1f}M total,",
          f"embeddings {emb / 1e6:5.1f}M = {emb / total:.1%}")
