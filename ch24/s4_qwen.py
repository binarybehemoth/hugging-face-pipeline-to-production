import torch
from PIL import Image
from transformers import (AutoModelForImageTextToText,
                          AutoProcessor, BitsAndBytesConfig)

from lantern import data, hw, show

model_id = "Qwen/Qwen3.5-0.8B"
proc = AutoProcessor.from_pretrained(model_id)
photo = Image.open(data.photos()[3]["path"])       # P-04
msgs = [{"role": "user", "content": [
    {"type": "image", "image": photo},
    {"type": "text", "text": "What is in this photo?"}]}]
nf4 = BitsAndBytesConfig(load_in_4bit=True,
                         bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16)
for name, extra in (("16-bit", {}),
                    ("4-bit", {"quantization_config": nf4})):
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, device_map="auto", **extra)
    inputs = proc.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt").to(model.device)
    n_prompt = inputs["input_ids"].shape[1]
    with hw.peak() as p:
        ids = model.generate(**inputs, max_new_tokens=30,
                             do_sample=False)
    answer = proc.batch_decode(ids[:, n_prompt:],
                               skip_special_tokens=True)[0]
    weights = model.get_memory_footprint() / 1e6
    print(f"{name}: weights {weights:,.0f} MB, peak {p.gpu_mb:,.0f}"
          f" MB, {p.seconds:.0f} s")
    show.say("  " + answer.strip())
    del model
    hw.free()
