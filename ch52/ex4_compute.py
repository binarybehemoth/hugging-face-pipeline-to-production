"""Answer to exercise 4: compute data type of the 1.7B model in NF4."""
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

from ch18.measure import measure
from ch52.trade import perplexity
from lantern import hw

repo = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
ask = [{"role": "user", "content": "Describe a tent for rain."}]
hw.cap_gpu_memory()
for dtype in (torch.bfloat16, torch.float32, torch.float16):
    hw.free()
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        repo, device_map="auto", quantization_config=cfg)
    mb = torch.cuda.memory_allocated() // 2**20
    with hw.Timer() as t:
        ppl, bpc = perplexity(model, tok)
    speed = max(measure(model, tok, ask, max_new_tokens=64)["tokens_per_s"]
                for _ in range(2))
    print(f"compute {str(dtype)[6:]:9} {mb} MB, perplexity {ppl:.2f}"
          f" ({t.seconds:.1f} s), {speed:.1f} tokens/s")
    del model
