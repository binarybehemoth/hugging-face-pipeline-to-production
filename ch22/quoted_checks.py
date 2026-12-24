"""Companion of Chapter 22: facts quoted in the text but not printed.

22.2.1 ViT refuses 448 pixels; 22.7 depth by hand; 22.8 SuperPoint input.
"""
import torch
from datasets import load_dataset
from PIL import Image
from transformers import (AutoImageProcessor,
                          AutoModelForDepthEstimation,
                          AutoModelForImageClassification)

from lantern import data

leaf = load_dataset("AI-Lab-Makerere/beans", split="test")[0]["image"]
mid = "google/vit-base-patch16-224"
proc = AutoImageProcessor.from_pretrained(mid)
model = AutoModelForImageClassification.from_pretrained(mid)
big = proc(leaf, size={"height": 448, "width": 448},
           return_tensors="pt")
try:
    model(**big)
except ValueError as e:
    print("22.2.1", type(e).__name__, e)
with torch.no_grad():
    out = model(**big, interpolate_pos_encoding=True)
print("22.2.1 interpolated:", model.config.id2label[out.logits.argmax().item()])

pots = Image.open(data.photos()[13]["path"]).convert("RGB")
mid = "depth-anything/Depth-Anything-V2-Small-hf"
proc = AutoImageProcessor.from_pretrained(mid)
model = AutoModelForDepthEstimation.from_pretrained(mid)
inputs = proc(pots, return_tensors="pt")
with torch.no_grad():
    out = model(**inputs)
post = proc.post_process_depth_estimation(out, target_sizes=[(512, 512)])
print("22.7", tuple(inputs["pixel_values"].shape),
      tuple(out.predicted_depth.shape), sorted(post[0]))

pack = Image.open(data.photos()[6]["path"]).convert("RGB")
proc = AutoImageProcessor.from_pretrained("magic-leap-community/superpoint")
print("22.8", tuple(proc(pack, return_tensors="pt")["pixel_values"].shape),
      "do_grayscale default:", proc.do_grayscale)
