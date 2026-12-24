import torch
from PIL import Image
from transformers import (AutoImageProcessor,
                          AutoModelForKeypointDetection)

from lantern import data

pack = Image.open(data.photos()[6]["path"]).convert("RGB")  # P-07
mid = "magic-leap-community/superpoint"
proc = AutoImageProcessor.from_pretrained(mid)
model = AutoModelForKeypointDetection.from_pretrained(mid)
for gray in (False, True):                  # False: the default
    inputs = proc(pack, do_grayscale=gray, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)
    res = proc.post_process_keypoint_detection(
        out, target_sizes=[(512, 512)])[0]
    print(f"do_grayscale={gray}:", len(res["keypoints"]),
          tuple(res["descriptors"].shape))
