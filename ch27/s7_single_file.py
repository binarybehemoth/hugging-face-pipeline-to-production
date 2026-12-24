import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_single_file(
    "larch-catalog-style.safetensors",          # every weight
    config="stable-diffusion-v1-5/stable-diffusion-v1-5",
    dtype=torch.bfloat16,
    safety_checker=None, requires_safety_checker=False)
pipe.save_pretrained("larch-catalog-style")   # the folder layout
