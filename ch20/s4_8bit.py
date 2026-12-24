from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
msgs = [{"role": "user", "content": "What makes a tent warm?"}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")
model = AutoModelForCausalLM.from_pretrained(
    repo, device_map="auto",
    quantization_config=BitsAndBytesConfig(load_in_8bit=True))
try:                                    # a 36-token chat prompt
    model.generate(**enc.to(model.device), max_new_tokens=12,
                   do_sample=False)
except RuntimeError as e:
    print(type(e).__name__ + ":", str(e).splitlines()[0])
