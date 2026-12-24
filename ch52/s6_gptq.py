from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          GPTQConfig)

from lantern import data

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
gptq = GPTQConfig(bits=4, group_size=128, tokenizer=tok,
                  dataset=[d["text"] for d in data.handbook()])
model = AutoModelForCausalLM.from_pretrained(   # calibrates here
    repo, device_map="auto", quantization_config=gptq)
