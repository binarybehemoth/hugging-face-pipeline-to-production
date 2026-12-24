"""Answer to exercise 3: the page of s5_page.py at half the font size."""
import textwrap

from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor

import lantern
from lantern import data, show

doc = next(d for d in data.handbook() if d["id"] == "hb-007")
page = Image.new("RGB", (816, 1056), "white")
draw = ImageDraw.Draw(page)
y = 50
for line in doc["text"].splitlines():
    if not line.strip() or line.startswith("|---"):
        continue
    big = line.startswith("#")
    font = ImageFont.load_default(size=15 if big else 10)
    text = line.lstrip("# ").replace("|", "  ").strip()
    for part in textwrap.wrap(text, 80 if big else 128):
        if y < 1000:
            draw.text((50, y), part, fill="black", font=font)
        y += 21 if big else 15
page.save(lantern.work("ch24/hb-007-small.png"))

model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
proc = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, device_map="auto")
for question in ("Read the title of this page.", "How much does express shipping cost?"):
    print("Q:", question)
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": page},
        {"type": "text", "text": question}]}]
    for kwargs in ({"do_image_splitting": False}, {}):
        inputs = proc.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
            processor_kwargs=kwargs).to(model.device)
        tiles = inputs["pixel_values"].shape[1]
        n_prompt = inputs["input_ids"].shape[1]
        ids = model.generate(**inputs, max_new_tokens=30, do_sample=False)
        answer = proc.batch_decode(ids[:, n_prompt:], skip_special_tokens=True)[0]
        show.say(f"tiles {tiles:2}:{answer}", indent="  ")
