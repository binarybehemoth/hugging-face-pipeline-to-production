"""Companion of s3_zeroshot.py: CLIP by hand (numbers quoted in 22.3)."""
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from lantern import data

mid = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
model = AutoModel.from_pretrained(mid)
proc = AutoProcessor.from_pretrained(mid)
photo = Image.open(data.photos()[6]["path"]).convert("RGB")
texts = ["This is a photo of a backpack.",
         "This is a photo of a pair of boots."]
inputs = proc(text=texts, images=photo, return_tensors="pt",
              padding=True)
with torch.no_grad():
    out = model(**inputs)
    img = model.get_image_features(
        pixel_values=inputs["pixel_values"])
    txt = model.get_text_features(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"]).pooler_output
print(type(img).__name__, tuple(img.pooler_output.shape),
      tuple(txt.shape))
img = torch.nn.functional.normalize(img.pooler_output, dim=-1)
txt = torch.nn.functional.normalize(txt, dim=-1)
scale = model.logit_scale.exp().item()
cos = img @ txt.T
print("cosine", cos.numpy().round(3), "scale", round(scale, 1))
print("by hand", (scale * cos).softmax(-1).numpy().round(3))
print("model  ", out.logits_per_image.softmax(-1).numpy().round(3))
