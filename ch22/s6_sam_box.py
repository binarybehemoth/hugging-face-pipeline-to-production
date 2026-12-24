"""Companion of s6_sam.py: a box prompt asks for one mask (22.6.2)."""
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor

from lantern import data

kettle = Image.open(data.photos()[14]["path"])        # P-15
mid = "facebook/sam2.1-hiera-tiny"
proc = Sam2Processor.from_pretrained(mid)
model = Sam2Model.from_pretrained(mid)
inputs = proc(images=kettle, input_boxes=[[[140, 70, 410, 455]]],
              return_tensors="pt")
with torch.no_grad():
    out = model(**inputs, multimask_output=False)
masks = proc.post_process_masks(
    out.pred_masks, inputs["original_sizes"])[0][0]
print(tuple(out.pred_masks.shape), "iou",
      out.iou_scores[0, 0].numpy().round(3), "area",
      masks.float().mean((1, 2)).numpy().round(3))
