import numpy as np
import torch
from diffusers import (ControlNetModel,
                       StableDiffusionControlNetPipeline)
from PIL import Image, ImageFilter

from ch28.common import lcm_pipeline, side_by_side
from lantern import data, hw, work


def edge_map(image, blur=1, threshold=24):     # as in s3
    gray = image.convert("L").filter(ImageFilter.GaussianBlur(blur))
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edges = edges.point(lambda v: 255 * (v > threshold))
    return edges.convert("RGB")


device = hw.device()
tent = Image.open(data.photos()[0]["path"]).convert("RGB")  # P-01
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/control_v11p_sd15_canny",
    variant="fp16", dtype=torch.bfloat16)
ctl = StableDiffusionControlNetPipeline.from_pipe(
    lcm_pipeline(), controlnet=controlnet, dtype=torch.bfloat16)
ctl.enable_attention_slicing()
if device == "cuda":
    ctl.enable_model_cpu_offload()
else:
    ctl.to(device)
prompt = "a red dome tent on snow in the mountains, photo"
negative = "drawing, sketch, lines, text, watermark, blurry"
pictures = []
for blur, threshold in [(1, 24), (2, 8)]:
    edges = edge_map(tent, blur=blur, threshold=threshold)
    white = (np.asarray(edges)[..., 0] > 0).mean()
    generator = torch.Generator(device).manual_seed(5)
    out = ctl(prompt, image=edges, negative_prompt=negative,
              num_inference_steps=6, guidance_scale=1.6,
              generator=generator)
    pictures += [edges, out.images[0]]
    print(f"blur {blur}, threshold {threshold}: {white:.1%} white")
side_by_side(pictures).save(work("ch28/ex2_edges.png"))
