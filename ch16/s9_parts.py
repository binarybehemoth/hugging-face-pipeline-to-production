from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

from lantern import show

photo = Image.new("RGB", (640, 480), (90, 120, 80))
msgs = [{"role": "user", "content": [
    {"type": "image", "image": photo},
    {"type": "text", "text": "Is this tent fly green or blue?"}]}]
proc = AutoProcessor.from_pretrained(
    "HuggingFaceTB/SmolVLM-256M-Instruct")
text = proc.apply_chat_template(msgs, add_generation_prompt=True)
show.say(repr(text))
enc = proc.apply_chat_template(msgs, add_generation_prompt=True,
                               tokenize=True, return_dict=True,
                               return_tensors="pt")
ids = enc["input_ids"][0].tolist()
img = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
print(ids.count(img), "of", len(ids), "ids are", proc.image_token)
print("pixel_values:", tuple(enc["pixel_values"].shape))
qwen = AutoProcessor.from_pretrained("Qwen/Qwen3.5-0.8B")
qtext = qwen.apply_chat_template(msgs, add_generation_prompt=True)
show.say(repr(qtext))
tok = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-360M-Instruct")
try:
    tok.apply_chat_template(msgs, tokenize=False)
except TypeError as e:
    print("SmolLM2:", type(e).__name__, e)
