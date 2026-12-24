import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import Sam2Model, Sam2Processor

from lantern import data, plots

kettle = Image.open(data.photos()[14]["path"])        # P-15
mid = "facebook/sam2.1-hiera-tiny"
proc = Sam2Processor.from_pretrained(mid)   # not AutoProcessor
model = Sam2Model.from_pretrained(mid)      # not AutoModel
inputs = proc(images=kettle, input_points=[[[[269, 360]]]],
              input_labels=[[[1]]], return_tensors="pt")
with torch.no_grad():
    out = model(**inputs)                   # 3 masks by default
masks = proc.post_process_masks(
    out.pred_masks, inputs["original_sizes"])[0][0]
print(tuple(out.pred_masks.shape), "->", tuple(masks.shape),
      masks.dtype)
print("iou", out.iou_scores[0, 0].numpy().round(3), "area",
      masks.float().mean((1, 2)).numpy().round(3))
gray = kettle.convert("L")                  # photo + 3 masks
ImageDraw.Draw(gray).ellipse((254, 345, 284, 375), 255, 0, 6)
strip = np.hstack([np.asarray(gray), *masks.numpy() * 255])
plots.save_image(strip, 22, "sam-point")
