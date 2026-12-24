from transformers import AutoModelForCausalLM, AutoTokenizer

from ch16.shop_chat import CHAT

repo = "hf-internal-testing/tiny-random-LlamaForCausalLM"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)
out = tok.apply_chat_template(CHAT)
print(type(out).__name__, list(out), len(out["input_ids"]))
inputs = tok.apply_chat_template(CHAT, add_generation_prompt=True,
                                 return_tensors="pt")
print({k: tuple(v.shape) for k, v in inputs.items()})
gen = model.generate(**inputs, max_new_tokens=4, do_sample=False)
n = inputs["input_ids"].shape[1]
print("new ids:", gen[0, n:].tolist())
old = tok.apply_chat_template(CHAT, return_tensors="pt")
try:
    model.generate(old)
except AttributeError as e:
    print("2024 form:", type(e).__name__, repr(str(e)))
ids = tok.apply_chat_template(CHAT, return_dict=False)
print("return_dict=False:", type(ids).__name__, len(ids))
text = tok.apply_chat_template(CHAT, tokenize=False)
for kw in ({}, {"add_special_tokens": False}):
    ids = tok(text, **kw)["input_ids"]
    print(kw, tok.convert_ids_to_tokens(ids)[:4])
