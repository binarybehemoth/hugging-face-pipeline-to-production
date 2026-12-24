import torch
from torchao.quantization import (Int4WeightOnlyConfig,
                                  Int8WeightOnlyConfig)
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          QuantoConfig, TorchAoConfig)

from ch18.measure import measure
from ch52.trade import perplexity
from lantern import hw, show

int4 = Int4WeightOnlyConfig(group_size=128)
configs = {"torchao int8": TorchAoConfig(Int8WeightOnlyConfig()),
           "torchao int4": TorchAoConfig(int4),
           "quanto int8": QuantoConfig(weights="int8"),
           "quanto int4": QuantoConfig(weights="int4")}
repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
ask = [{"role": "user", "content": "Why dry a tent first?"}]
rows = []
for name, config in configs.items():
    hw.free()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            repo, device_map="auto", quantization_config=config)
    except RuntimeError as e:
        first = " ".join(str(e).split()[:5])
        print(f"{name}: {type(e).__name__}: {first}...")
        continue
    gpu = torch.cuda.memory_allocated() // 2**20
    foot = model.get_memory_footprint() // 2**20
    speed = measure(model, tok, ask, max_new_tokens=32)
    weight = model.model.layers[0].mlp.down_proj.weight
    ppl = perplexity(model, tok)[0]
    rows.append([name, type(weight).__name__, gpu, foot,
                 speed["tokens_per_s"], ppl])
    del model
show.table(rows, headers=["method", "weight class", "GPU MB",
                          "footprint", "tok/s", "ppl"], floats=2)
