import numpy as np
import torch
from diffusers import DiffusionPipeline, LCMScheduler
from PIL import Image

from lantern import data, hw

device = hw.device()
pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    variant="fp16", dtype=torch.bfloat16,
    safety_checker=None, requires_safety_checker=False)
pipe.load_lora_weights(
    "latent-consistency/lcm-lora-sdv1-5",
    weight_name="pytorch_lora_weights.safetensors")
pipe.fuse_lora()                          # merge into the UNet
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(device)
pipe.enable_attention_slicing()

photo = data.photos()[0]                  # how P-01 was made
generator = torch.Generator(device).manual_seed(photo["seed"])
with hw.peak() as p:
    out = pipe(photo["prompt"],
               negative_prompt=photo["negative_prompt"],
               num_inference_steps=6, guidance_scale=1.6,
               generator=generator)
shipped = np.asarray(Image.open(photo["path"]).convert("RGB"))
same = np.array_equal(np.asarray(out.images[0]), shipped)
print(photo["id"], photo["product"], "| seed", photo["seed"])
print(f"6 steps: {p.seconds:.1f} s, peak GPU {p.gpu_mb:,.0f} MB")
print("identical to the shipped file:", same)
