from transformers import AutoModelForCausalLM

import lantern

folder = lantern.work("ch52/smollm2-360m-nf4")
model = AutoModelForCausalLM.from_pretrained(folder,
                                             device_map="auto")
model.push_to_hub("your-name/smollm2-360m-nf4", private=True)
