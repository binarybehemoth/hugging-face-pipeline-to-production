# Exercise 2: the LCM pipeline of s5_lcm.py with the tiny autoencoder in place of the original.
import numpy as np
import torch
from diffusers import AutoencoderTiny, DiffusionPipeline, LCMScheduler
from PIL import Image

import lantern
from lantern import data, hw

device = hw.device()
tiny = AutoencoderTiny.from_pretrained("madebyollin/taesd", dtype=torch.bfloat16)
pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    variant="fp16", dtype=torch.bfloat16, vae=tiny,
    safety_checker=None, requires_safety_checker=False)
pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5",
                       weight_name="pytorch_lora_weights.safetensors")
pipe.fuse_lora()
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(device)
pipe.enable_attention_slicing()
photo = data.photos()[0]
for run in (1, 2):                      # the first run includes warm-up
    generator = torch.Generator(device).manual_seed(photo["seed"])
    with hw.peak() as p:
        out = pipe(photo["prompt"], negative_prompt=photo["negative_prompt"],
                   num_inference_steps=6, guidance_scale=1.6, generator=generator)
    print(f"run {run}: {p.seconds:.1f} s, peak GPU {p.gpu_mb:,.0f} MB")
img = np.asarray(out.images[0]).astype(float)
ref = np.asarray(Image.open(photo["path"]).convert("RGB")).astype(float)
mse = (((img - ref) / 255) ** 2).mean()
print(f"PSNR against the shipped P-01: {-10 * np.log10(mse):.1f} dB")
pair = Image.new("RGB", (1024, 512))
pair.paste(Image.open(photo["path"]).convert("RGB"), (0, 0))
pair.paste(out.images[0], (512, 0))
pair.save(str(lantern.work("ch27/ex2_taesd_pair.png")))
print("saved work/ch27/ex2_taesd_pair.png")
