"""Answers to the exercises of Chapter 45 (run it in this folder; it needs the GPU)."""
import gc

import torch
from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from ch44.lora import lora_config
from ch45.qlora import MODEL_ID, bnb_config, ensure_qlora
from lantern import hw


def gpu():
    return torch.cuda.memory_allocated() / 2**20


def step(model, opt, batch, length):
    x = torch.randint(100, 40000, (batch, length), device=model.device)
    model(input_ids=x, labels=x).loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


def lora_model(checkpointing=True):
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", quantization_config=bnb_config())
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=checkpointing)
    model = get_peft_model(model, lora_config(r=16))
    model.train()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4)
    return model, opt


def clear(*objs):
    del objs
    gc.collect()
    torch.cuda.empty_cache()


cap = hw.cap_gpu_memory()
print(f"cap {cap:,.0f} MB")

# Exercise 1: no double quantization
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=False,
                         bnb_4bit_compute_dtype=torch.bfloat16)
m = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto",
                                         quantization_config=bnb)
st = m.model.layers[0].self_attn.q_proj.weight.quant_state
print(f"ex1: without double quantization {gpu():,.0f} MB on the GPU,"
      f" footprint {m.get_memory_footprint() / 2**20:,.0f} MB;"
      f" absmax {st.absmax.dtype}, nested {st.nested}")
del m, st
clear()

# Exercise 2: 512 tokens, largest batch under the cap
model, opt = lora_model()
step(model, opt, 1, 512)
for batch in (1, 2, 3, 4, 5, 6):
    try:
        step(model, opt, batch, 512)
        with hw.peak() as p:
            step(model, opt, batch, 512)
        print(f"ex2: {batch} x 512: peak {p.gpu_mb:,.0f} MB,"
              f" {p.seconds:.1f} s")
    except torch.OutOfMemoryError as e:
        print(f"ex2: {batch} x 512: OutOfMemoryError",
              str(e).splitlines()[0][:70])
        opt.zero_grad(set_to_none=True)
        break
del model, opt
clear()

# Exercise 3: no activation checkpointing
model, opt = lora_model(checkpointing=False)
print("ex3: checkpointing", model.is_activation_checkpointing)
step(model, opt, 1, 256)
for batch in (1, 2, 4):
    try:
        step(model, opt, batch, 256)
        with hw.peak() as p:
            step(model, opt, batch, 256)
        print(f"ex3: {batch} x 256 without checkpointing:"
              f" peak {p.gpu_mb:,.0f} MB, {p.seconds:.1f} s")
    except torch.OutOfMemoryError as e:
        print(f"ex3: {batch} x 256 without checkpointing:"
              " OutOfMemoryError", str(e).splitlines()[0][:70])
        opt.zero_grad(set_to_none=True)
        break
del model, opt
clear()

# Exercise 4: layer 0's q_proj, a fresh quantization of W + delta
# against the in-place merge
import bitsandbytes.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open


def changed(a, b):
    return (int(((a >> 4) != (b >> 4)).sum())
            + int(((a & 15) != (b & 15)).sum()))


base = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, device_map="auto", quantization_config=bnb_config())
pm = PeftModel.from_pretrained(base, ensure_qlora())
lay = pm.base_model.model.model.layers[0].self_attn.q_proj
A = lay.lora_A["default"].weight
B = lay.lora_B["default"].weight
delta = (B @ A) * lay.scaling["default"]
before = lay.base_layer.weight.data.clone()
with safe_open(hf_hub_download(MODEL_ID, "model.safetensors"),
               "pt") as f:
    W = f.get_tensor("model.layers.0.self_attn.q_proj.weight")
W = W.to(delta.device)
print(f"ex4: mean |delta| {delta.abs().mean():.2e}, mean |W|"
      f" {W.float().abs().mean():.2e}")
q_w, _ = F.quantize_4bit(W, quant_type="nf4", blocksize=64)
q_wd, _ = F.quantize_4bit((W.float() + delta).to(W.dtype),
                          quant_type="nf4", blocksize=64)
n = 2 * q_w.numel()
print(f"ex4: loaded codes = NF4(W): {changed(before, q_w) == 0}")
print(f"ex4: NF4(W + delta) vs NF4(W): {changed(q_w, q_wd):,} of"
      f" {n:,} codes differ")
merged = pm.merge_and_unload()
after = merged.model.layers[0].self_attn.q_proj.weight.data
print(f"ex4: in-place merge: {changed(before, after):,} of {n:,}"
      " codes differ")
