# Exercise 3, second part: does slice_size="max" let the denoiser fit at 768 x 768, and then does tiling matter?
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
pipe.enable_attention_slicing("max")          # one head at a time
prompt = "a green dome camping tent on a plain light gray backdrop"
generator = torch.Generator(device).manual_seed(7)
try:
    with hw.peak() as p:
        lat = pipe(prompt, height=768, width=768, num_inference_steps=4,
                   generator=generator, output_type="latent").images
    print(f"denoising at 768: {p.seconds / 4:.1f} s/step, peak {p.gpu_mb:,.0f} MB")
except torch.OutOfMemoryError as e:
    print("denoising at 768: OutOfMemoryError", str(e).splitlines()[0][:60])
    raise SystemExit
for tiling in (False, True):
    if tiling:
        pipe.vae.enable_tiling()
    hw.free()
    try:
        with hw.peak() as p, torch.no_grad():
            pipe.vae.decode(lat / pipe.vae.config.scaling_factor)
        print(f"decode, tiling {tiling}: peak {p.gpu_mb:,.0f} MB")
    except torch.OutOfMemoryError as e:
        print(f"decode, tiling {tiling}: OutOfMemoryError", str(e).splitlines()[0][:60])
