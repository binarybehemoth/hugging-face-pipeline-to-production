import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

from lantern import data, hw, show

repo = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
bnb = BitsAndBytesConfig(load_in_4bit=True,
                         bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(repo)
with hw.peak() as load:
    model = AutoModelForCausalLM.from_pretrained(
        repo, device_map="auto", quantization_config=bnb)
q = model.model.layers[0].self_attn.q_proj
print(type(q).__name__, q.weight.dtype, tuple(q.weight.shape),
      "| embeddings:", model.model.embed_tokens.weight.dtype)
print(f"loaded in {load.seconds:.0f} s, on the GPU"
      f" {torch.cuda.memory_allocated() / 2**20:,.0f} MB")

ask = "How many days do I have to return an item? One sentence."
msgs = [{"role": "user",
         "content": data.handbook()[1]["text"] + "\n\n" + ask}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")
enc = enc.to(model.device)
out = model.generate(**enc, max_new_tokens=64, do_sample=False)
reply = out[0, enc["input_ids"].shape[1]:]
show.say(show.safe(tok.decode(reply, skip_special_tokens=True)))
