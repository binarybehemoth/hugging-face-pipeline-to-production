# Exercise 3: one 768 x 768 picture with attention slicing, with and without VAE tiling, under a memory cap.
import torch
from diffusers import DiffusionPipeline

from lantern import hw

cap = hw.cap_gpu_memory()
print(f"cap: {cap:,.0f} MB")
device = hw.device()
pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    variant="fp16", dtype=torch.bfloat16,
    safety_checker=None, requires_safety_checker=False).to(device)
pipe.enable_attention_slicing()
prompt = "a green dome camping tent on a plain light gray backdrop"
for tiling in (False, True):
    if tiling:
        pipe.vae.enable_tiling()
    generator = torch.Generator(device).manual_seed(7)
    try:
        with hw.peak() as p:
            lat = pipe(prompt, height=768, width=768, num_inference_steps=4,
                       generator=generator, output_type="latent").images
        unet_peak = p.gpu_mb
        with hw.peak() as p, torch.no_grad():
            pipe.vae.decode(lat / pipe.vae.config.scaling_factor)
        print(f"tiling {tiling}: denoising peak {unet_peak:,.0f} MB, "
              f"decode peak {p.gpu_mb:,.0f} MB")
    except torch.OutOfMemoryError as e:
        print(f"tiling {tiling}: OutOfMemoryError", str(e).splitlines()[0][:60])
    hw.free()
