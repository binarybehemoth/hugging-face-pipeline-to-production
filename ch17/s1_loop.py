import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import hw, show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
msgs = [{"role": "user",
         "content": "In one sentence, what is a tent footprint?"}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")

@torch.no_grad()
def loop(use_cache):
    ids = step = enc["input_ids"]
    cache = None
    for _ in range(30):
        out = model(input_ids=step, cache=cache,
                    use_cache=use_cache)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        if nxt.item() == tok.eos_token_id:
            return ids, out.cache
        cache, step = out.cache, (nxt if use_cache else ids)
    return ids, cache

with hw.Timer() as t:
    slow, _ = loop(use_cache=False)
with hw.Timer() as t_cache:
    fast, cache = loop(use_cache=True)
gen = model.generate(**enc, max_new_tokens=30, do_sample=False)
print(f"no cache {t}, cache {t_cache} | same tokens:",
      torch.equal(slow, fast), torch.equal(fast, gen))
n, keys = enc["input_ids"].shape[1], cache.layers[0].keys
print("prompt", n, "-> output", gen.shape[1], "|", keys.shape)
show.say(tok.decode(gen[0, n:], skip_special_tokens=True))
