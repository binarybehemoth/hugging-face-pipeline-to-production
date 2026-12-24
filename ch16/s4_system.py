from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import show

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             device_map="auto")

def reply(msgs, n=40, **kwargs):
    inputs = tok.apply_chat_template(msgs, return_tensors="pt",
                                     **kwargs).to(model.device)
    out = model.generate(**inputs, max_new_tokens=n,
                         do_sample=False)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:])

q = {"role": "user", "content": "Is a 3-season tent enough for"
     " camping in snow? Answer in one sentence."}
shop = ("You are the assistant of Larch & Lantern, an outdoor"
        " gear shop. Answer in at most 12 words.")
for system in [None, shop]:
    msgs = [q] if system is None else [
        {"role": "system", "content": system}, q]
    text = reply(msgs, add_generation_prompt=True)
    show.say(f"[{show.cut(system, 24)}] {show.safe(text)}")

ask = {"role": "user", "content": "Give the shipping time for"
       " standard delivery as JSON with the keys min_days and"
       " max_days. It takes 3 to 6 business days."}
pre = {"role": "assistant", "content": '{"min_days":'}
print(repr(reply([ask, pre], n=20, continue_final_message=True)))
