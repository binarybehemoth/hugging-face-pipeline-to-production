from PIL import Image
from transformers import (AutoModelForImageTextToText,
                          AutoProcessor)

from lantern import data

model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
proc = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, device_map="auto")
print(type(model).__name__, model.device, model.dtype)

photo = Image.open(data.photos()[15]["path"])      # P-16
msgs = [{"role": "user", "content": [
    {"type": "image", "image": photo},
    {"type": "text", "text": "What is this product?"}]}]
inputs = proc.apply_chat_template(
    msgs, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt",
    processor_kwargs={"do_image_splitting": False},
).to(model.device)
for key, value in inputs.items():
    print(f"{key:21}", tuple(value.shape), value.dtype)

ids = model.generate(**inputs, max_new_tokens=30, do_sample=False)
new = ids[:, inputs["input_ids"].shape[1]:]
print(proc.post_process_image_text_to_text(new))
print(repr(proc.batch_decode(ids, skip_special_tokens=True)[0]))
