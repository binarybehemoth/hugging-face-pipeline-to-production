# Companion file of 17.10 (output not printed in the book): is greedy output the same across runs, data types,
# devices and batch shapes? Is seeded sampling repeatable? Needs a CUDA GPU for the first half.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
q = [{"role": "user", "content": "Explain how to waterproof the seams of a tent."}]
other = [{"role": "user", "content": "What should I check before a long hike in the mountains?"}]
print("cuda:", torch.cuda.is_available())


def gen(model, chats, **kw):
    enc = tok.apply_chat_template(chats, add_generation_prompt=True, padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=80, min_new_tokens=80, **kw)
    return out[:, enc["input_ids"].shape[1]:].cpu()


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
        if x != y:
            return i
    return None


res = {}
m = AutoModelForCausalLM.from_pretrained(repo, device_map="cuda")  # bfloat16
res["gpu bf16 #1"] = gen(m, [q], do_sample=False)[0]
res["gpu bf16 #2"] = gen(m, [q], do_sample=False)[0]
res["gpu bf16 batch of 2 (left pad)"] = gen(m, [q, other], do_sample=False)[0]
res["gpu bf16 batch, q second"] = gen(m, [other, q], do_sample=False)[1]
set_seed(0); s1 = gen(m, [q], do_sample=True, temperature=0.8)[0]
set_seed(0); s2 = gen(m, [q], do_sample=True, temperature=0.8)[0]
s3 = gen(m, [q], do_sample=True, temperature=0.8)[0]
print("sampling seed 0 twice equal:", torch.equal(s1, s2), "| third without reseed equal:", torch.equal(s1, s3))
del m; torch.cuda.empty_cache()
m = AutoModelForCausalLM.from_pretrained(repo, device_map="cuda", dtype=torch.float32)
res["gpu fp32"] = gen(m, [q], do_sample=False)[0]
del m; torch.cuda.empty_cache()
m = AutoModelForCausalLM.from_pretrained(repo, device_map="cpu", dtype=torch.float32)
res["cpu fp32"] = gen(m, [q], do_sample=False)[0]
del m
m = AutoModelForCausalLM.from_pretrained(repo, device_map="cpu")
res["cpu bf16"] = gen(m, [q], do_sample=False)[0]
ref = res["gpu bf16 #1"]
for k, v in res.items():
    d = first_diff(ref, v)
    print(f"{k:32s} same 80 tokens: {d is None} | first difference at token {d}")
print("reference text:", repr(tok.decode(ref, skip_special_tokens=True)[:200]))
print("cpu fp32 text :", repr(tok.decode(res["cpu fp32"], skip_special_tokens=True)[:200]))
