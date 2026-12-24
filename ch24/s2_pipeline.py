from PIL import Image, ImageDraw
from transformers import pipeline

from lantern import show

shelf = Image.new("RGB", (640, 480), (232, 232, 232))
draw = ImageDraw.Draw(shelf)
for box, color in (([60, 300, 220, 430], (40, 90, 60)),
                   ([260, 250, 400, 430], (140, 70, 40)),
                   ([450, 330, 560, 430], (60, 60, 150))):
    draw.rectangle(box, fill=color)
draw.ellipse([480, 120, 600, 240], fill=(220, 180, 40))
draw.line([0, 430, 640, 430], fill=(150, 150, 150), width=4)

pipe = pipeline("image-text-to-text",
                model="HuggingFaceTB/SmolVLM-256M-Instruct")
for question in ("What is in this picture?",
                 "How many boxes are there?"):
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": shelf},
        {"type": "text", "text": question}]}]
    out = pipe(text=msgs, max_new_tokens=40,
               processor_kwargs={"do_image_splitting": False})
    reply = out[0]["generated_text"][-1]
    show.say(f"{question} -> {reply['role']}:{reply['content']}")

for call in (lambda: pipe(shelf, text="How many boxes?"),
             lambda: pipe(text=msgs, images=[shelf])):
    try:
        call()
    except ValueError as e:
        show.say("ValueError: " + str(e).split(". ")[0])
