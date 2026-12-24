from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          set_seed)

from lantern import show

repo = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             device_map="auto")
gc = model.generation_config
print("sampling:", gc.do_sample, "temperature", gc.temperature,
      "top_k", gc.top_k, "top_p", gc.top_p)
msgs = [{"role": "user", "content": "A tent costs USD 240 and is"
         " 15% off. What is the price? Answer with the number."}]
close = tok.convert_tokens_to_ids("</think>")
for think in (True, False):
    inputs = tok.apply_chat_template(
        msgs, add_generation_prompt=True, enable_thinking=think,
        return_tensors="pt").to(model.device)
    tail = tok.decode(inputs["input_ids"][0, -5:])
    print(f"enable_thinking={think}: ...{tail!r}")
    set_seed(0)
    out = model.generate(**inputs, max_new_tokens=800)
    new = out[0, inputs["input_ids"].shape[1]:].tolist()
    k = new.index(close) + 1 if close in new else 0
    print(f"  {len(new)} new tokens, {k} of them thinking")
    answer = tok.decode(new[k:], skip_special_tokens=True)
    last = answer.strip().splitlines()[-1]
    show.say("  last line: " + show.safe(last), indent="  ")
