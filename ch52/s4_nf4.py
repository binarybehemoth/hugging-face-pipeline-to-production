import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

from ch52.trade import perplexity
from lantern import hw, show


def bnb(**kw):                           # 4-bit, bf16 compute
    return BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
        **kw)


configs = {"bfloat16": None,
           "fp4 (default)": bnb(),
           "nf4": bnb(bnb_4bit_quant_type="nf4"),
           "nf4 + double": bnb(bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True)}
repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
rows = []
for name, config in configs.items():
    hw.free()                            # empty the GPU between
    model = AutoModelForCausalLM.from_pretrained(
        repo, device_map="auto", quantization_config=config)
    gpu = torch.cuda.memory_allocated() // 2**20
    foot = model.get_memory_footprint() // 2**20
    ppl, _ = perplexity(model, tok)
    rows.append([name, gpu, foot, ppl])
    del model
show.table(rows, headers=["weights", "GPU MB", "footprint MB",
                          "perplexity"], floats=2)
