import torch
from transformers import AutoModelForCausalLM

from lantern import hw

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
model = AutoModelForCausalLM.from_pretrained(repo,
                                             device_map="auto")
MB = 2**20
weights = torch.cuda.memory_allocated() / MB
print(f"{model.device} {model.dtype}:"
      f" {model.num_parameters():,} parameters, {weights:.0f} MB")

def run(batch, length, keep):
    ids = torch.randint(100, 40000, (batch, length),
                        device=model.device)
    with torch.no_grad(), hw.peak() as p:
        out = model(input_ids=ids, logits_to_keep=keep)
    cache = sum(layer.keys.nbytes + layer.values.nbytes
                for layer in out.cache.layers) / MB
    print(f"{batch} x {length:4}  cache {cache:4.1f} MB"
          f"  logits {out.logits.nbytes / MB:5.1f} MB"
          f"  peak +{p.gpu_mb - weights:4.0f} MB")

for length in (512, 1024, 2048):
    run(1, length, keep=1)
run(8, 256, keep=0)              # logits for every position
run(8, 256, keep=1)              # logits for the last one only

free, total = torch.cuda.mem_get_info()         # the whole card
print(f"allocated {torch.cuda.memory_allocated() / MB:.0f} MB,"
      f" reserved {torch.cuda.memory_reserved() / MB:.0f} MB,"
      f" footprint {model.get_memory_footprint() / MB:.0f} MB")
print(f"card: {total / MB:,.0f} MB, free now {free / MB:,.0f} MB")
