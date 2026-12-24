from PIL import Image
from transformers import (AutoModelForImageTextToText,
                          AutoProcessor)

from lantern import data, show

model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
proc = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, device_map="auto")
NOUN = {"tents": "tent", "boots": "boot", "packs": "backpack",
        "cookware": "pot", "lights": "lantern",
        "sleeping-bags": "sleeping bag", "water": "water filter",
        "P-10": "glove", "P-11": "beanie", "P-12": "sock"}


def is_there(image, thing):
    """Ask a yes-or-no question; return the word and its p."""
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": f"Is there a {thing} in this"
                                 " photo? Answer yes or no."}]}]
    inputs = proc.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
        processor_kwargs={"do_image_splitting": False},
    ).to(model.device)
    out = model.generate(**inputs, max_new_tokens=1,
                         do_sample=False, output_scores=True,
                         return_dict_in_generate=True)
    p = out.scores[0][0].float().softmax(-1)
    best = int(p.argmax())
    return proc.decode([best]).strip().lower(), p[best].item()


yes_own, yes_dog, denied = 0, 0, []
for photo in data.photos():
    image = Image.open(photo["path"])
    noun = NOUN.get(photo["id"]) or NOUN[photo["category"]]
    answer, p = is_there(image, noun)
    if answer == "yes":
        yes_own += 1
    else:
        denied.append(f"{photo['id']} {noun} {p:.2f}")
    yes_dog += is_there(image, "dog")[0] == "yes"
print(f"its own product: yes {yes_own} of 24")
print(f"a dog:           yes {yes_dog} of 24")
show.say("said no to: " + ", ".join(denied))
