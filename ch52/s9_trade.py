import json

import torch
from torchao.quantization import Int8WeightOnlyConfig
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, TorchAoConfig)

import lantern
from ch18.measure import measure
from ch52.trade import perplexity
from lantern import hw, show

kinds = {"bf16": None,
         "int8": TorchAoConfig(Int8WeightOnlyConfig()),
         "nf4": BitsAndBytesConfig(
             load_in_4bit=True, bnb_4bit_quant_type="nf4",
             bnb_4bit_use_double_quant=True,
             bnb_4bit_compute_dtype=torch.bfloat16)}
repos = ["HuggingFaceTB/SmolLM2-360M-Instruct", "Qwen/Qwen3-0.6B",
         "HuggingFaceTB/SmolLM2-1.7B-Instruct"]
ask = [{"role": "user", "content": "Describe a tent for rain."}]
hw.cap_gpu_memory()                 # fail instead of spilling
rows = []
for repo in repos:
    tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
    batch = tok.apply_chat_template([ask] * 16, padding=True,
                                    add_generation_prompt=True,
                                    return_tensors="pt")
    for kind, config in kinds.items():
        if kind == "bf16" and "1.7B" in repo:
            continue                # 3.4 GB of weights: no room
        hw.free()
        model = AutoModelForCausalLM.from_pretrained(
            repo, device_map="auto", quantization_config=config)
        mb = torch.cuda.memory_allocated() // 2**20
        one = max(measure(model, tok, ask, max_new_tokens=64)
                  ["tokens_per_s"] for _ in range(2))  # best of 2
        enc = batch.to(model.device)
        model.generate(**enc, max_new_tokens=2)       # warm-up
        with hw.peak() as p:
            model.generate(**enc, max_new_tokens=64,
                           min_new_tokens=64, do_sample=False)
        ppl, bpc = perplexity(model, tok)
        x16 = round(16 * 64 / p.seconds)    # tokens/s, batch 16
        rows.append([repo.split("/")[1][:12], kind, mb,
                     f"{one:.1f}", x16, f"{ppl:.2f}", f"{bpc:.3f}"])
        del model
show.table(rows, headers=["model", "type", "MB", "tok/s", "x16",
                          "ppl", "bits/ch"], align="llrrrrr")
lantern.work("ch52/trade.json").write_text(json.dumps(rows))
