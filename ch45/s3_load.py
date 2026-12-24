import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from lantern import show

bnb = BitsAndBytesConfig(load_in_4bit=True,
                         bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    device_map="auto", quantization_config=bnb)
mb = torch.cuda.memory_allocated() / 2**20
foot = model.get_memory_footprint() / 2**20
print(f"{mb:,.0f} MB on the GPU, footprint {foot:,.0f} MB")
q = model.model.layers[0].self_attn.q_proj
st = q.weight.quant_state            # how the codes are decoded
print(f"q_proj: {type(q).__name__}, {q.weight.dtype}"
      f" {tuple(q.weight.shape)} for {tuple(st.shape)}")
print(f"scales: 1 per {st.blocksize} weights, {st.absmax.dtype};"
      f" nested: 1 per {st.state2.blocksize} scales")
levels = " ".join(f"{v:.2f}" for v in st.code.tolist())
show.say(f"the 16 NF4 levels: {levels}")
emb = model.model.embed_tokens.weight
print(f"embeddings {emb.dtype} {tuple(emb.shape)}; lm_head tied:",
      model.lm_head.weight.data_ptr() == emb.data_ptr())
