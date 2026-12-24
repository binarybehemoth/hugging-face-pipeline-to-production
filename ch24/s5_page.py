import textwrap

from PIL import Image, ImageDraw, ImageFont
from transformers import (AutoModelForImageTextToText,
                          AutoProcessor)

import lantern
from lantern import data, plots, show

doc = next(d for d in data.handbook() if d["id"] == "hb-007")
page = Image.new("RGB", (816, 1056), "white")
draw = ImageDraw.Draw(page)
y = 50
for line in doc["text"].splitlines():
    if not line.strip() or line.startswith("|---"):
        continue
    big = line.startswith("#")
    font = ImageFont.load_default(size=30 if big else 20)
    text = line.lstrip("# ").replace("|", "  ").strip()
    for part in textwrap.wrap(text, 40 if big else 64):
        if y < 1000:
            draw.text((50, y), part, fill="black", font=font)
        y += 42 if big else 30
page.save(lantern.work("ch24/hb-007.png"))
plots.save_image(page, 24, "handbook-page")

model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
proc = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, device_map="auto")
questions = ["Read the title of this page.",
             "How much does express shipping cost?",
             "What does this page say about the return window?"]
for question in questions:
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
        ids = model.generate(**inputs, max_new_tokens=30,
                             do_sample=False)
        answer = proc.batch_decode(ids[:, n_prompt:],
                                   skip_special_tokens=True)[0]
        show.say(f"tiles {tiles:2}:{answer}", indent="  ")
