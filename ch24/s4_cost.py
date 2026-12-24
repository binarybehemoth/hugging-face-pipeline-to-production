from PIL import Image
from transformers import (AutoModelForImageTextToText,
                          AutoProcessor)

from lantern import data, hw, show

model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
proc = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, device_map="auto")
photo = Image.open(data.photos()[3]["path"])       # P-04
msgs = [{"role": "user", "content": [
    {"type": "image", "image": photo},
    {"type": "text", "text": "What is in this photo?"}]}]
image_id = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
settings = {"default": {},
            "longest_edge 1024": {"size": {"longest_edge": 1024}},
            "no splitting": {"do_image_splitting": False}}
for name, kwargs in settings.items():
    inputs = proc.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
        processor_kwargs=kwargs).to(model.device)
    tiles = inputs["pixel_values"].shape[1]
    n_image = int((inputs["input_ids"] == image_id).sum())
    n_prompt = inputs["input_ids"].shape[1]
    hw.free()
    with hw.peak() as p:
        ids = model.generate(**inputs, max_new_tokens=20,
                             do_sample=False)
    answer = proc.batch_decode(ids[:, n_prompt:],
                               skip_special_tokens=True)[0]
    print(f"{name:17} tiles {tiles:2} image tokens {n_image:5,}"
          f" {p.seconds:4.1f} s {p.gpu_mb:6,.0f} MB")
    print("   ", show.cut(answer.strip(), 58))

qwen = AutoProcessor.from_pretrained("Qwen/Qwen3.5-0.8B")
pad = qwen.tokenizer.convert_tokens_to_ids(qwen.image_token)
cap = {"longest_edge": 1024 * 1024, "shortest_edge": 256 * 256}
for (w, h), size in (((512, 512), None), ((4000, 3000), None),
                     ((4000, 3000), cap)):
    kwargs = {"size": size} if size else {}
    enc = qwen(text=[qwen.image_token],
               images=[photo.resize((w, h))],
               return_tensors="pt", **kwargs)
    n = int((enc["input_ids"] == pad).sum())
    print(f"Qwen3.5 {w}x{h}", "1 MP cap" if size else "default",
          f"{n:,} image tokens")
