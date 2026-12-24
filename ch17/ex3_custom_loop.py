"""Exercise 3 of Chapter 17: the cached greedy loop of 17.1.1 passed to
generate as custom_generate=, compared with built-in greedy decoding."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
msgs = [{"role": "user",
         "content": "In one sentence, what is a tent footprint?"}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")

def my_loop(model, input_ids, logits_processor, stopping_criteria,
            generation_config, **model_kwargs):
    ids, step, cache = input_ids, input_ids, None
    scores = None
    while True:
        out = model(input_ids=step, cache=cache, use_cache=True)
        logits = logits_processor(ids, out.logits[:, -1])
        nxt = logits.argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        cache, step = out.cache, nxt
        if stopping_criteria(ids, scores).all():
            return ids

mine = model.generate(**enc, max_new_tokens=30, custom_generate=my_loop)
ref = model.generate(**enc, max_new_tokens=30, do_sample=False)
print("same tokens:", torch.equal(mine, ref), tuple(mine.shape))
print(tok.decode(mine[0, enc["input_ids"].shape[1]:],
                 skip_special_tokens=True))
