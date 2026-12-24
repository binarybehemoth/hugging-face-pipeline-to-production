from PIL import Image
from transformers import AutoProcessor

from lantern import data

proc = AutoProcessor.from_pretrained(
    "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M")
print(type(proc).__name__, type(proc.image_processor).__name__,
      type(proc.tokenizer).__name__)
photo = Image.open(data.photos()[15]["path"])     # P-16
batch = proc(text=["a camping lantern", "a hiking boot"],
             images=photo, return_tensors="pt", padding=True)
for key, value in batch.items():
    print(f"{key:15}", tuple(value.shape))
