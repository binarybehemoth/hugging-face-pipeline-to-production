"""Answer to exercise 4: one-word labels for the 24 generated photos, scored against the category."""
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from lantern import data

model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
proc = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, device_map="auto")
ACCEPT = {"tents": {"tent", "tents", "shelter"},
          "boots": {"boot", "boots", "shoe", "shoes"},
          "packs": {"backpack", "bag", "pack", "rucksack"},
          "apparel": {"glove", "gloves", "hat", "beanie", "sock", "socks", "clothing"},
          "cookware": {"pot", "kettle", "pan", "cookware", "cup", "mug"},
          "lights": {"lantern", "lamp", "light"},
          "sleeping-bags": {"sleeping", "sleepingbag"},
          "water": {"filter", "bottle", "purifier"}}


def label(image):
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "Answer with one word: what object is in this photo?"}]}]
    inputs = proc.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
        return_tensors="pt", processor_kwargs={"do_image_splitting": False}).to(model.device)
    out = model.generate(**inputs, max_new_tokens=5, do_sample=False,
                         output_scores=True, return_dict_in_generate=True)
    new = out.sequences[0, inputs["input_ids"].shape[1]:]
    p = out.scores[0][0].float().softmax(-1).max().item()
    word = proc.decode(new, skip_special_tokens=True).strip().strip(".").lower()
    return word, p


right, p_right, p_wrong = 0, [], []
for photo in data.photos():
    word, p = label(Image.open(photo["path"]))
    ok = word.replace(" ", "") in ACCEPT[photo["category"]] or word.split()[0] in ACCEPT[photo["category"]]
    right += ok
    (p_right if ok else p_wrong).append(p)
    print(f"{photo['id']} {photo['category']:13} {word:12} {p:.2f} {'right' if ok else 'WRONG'}")
print(f"accuracy {right}/24 = {right / 24:.2f}")
print(f"mean p: right {sum(p_right) / len(p_right):.2f}, wrong {sum(p_wrong) / max(1, len(p_wrong)):.2f}")
floor = 0.5
kept = [p for p in p_right if p >= floor], [p for p in p_wrong if p >= floor]
print(f"with a floor of {floor}: keeps {len(kept[0])} right and {len(kept[1])} wrong labels")
