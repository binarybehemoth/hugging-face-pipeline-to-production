import torch
from diffusers import AutoencoderKL

from lantern import hw

hw.cap_gpu_memory()                 # raise instead of spilling
vae = AutoencoderKL.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    subfolder="vae", variant="fp16", dtype=torch.bfloat16,
).to(hw.device())
for size in (512, 768, 1024):
    z = torch.randn(1, 4, size // 8, size // 8,
                    device=vae.device, dtype=vae.dtype)
    for tiling in (False, True):
        vae.enable_tiling() if tiling else vae.disable_tiling()
        try:
            with hw.peak() as p, torch.no_grad():
                vae.decode(z)
            result = f"peak {p.gpu_mb:,.0f} MB"
        except torch.OutOfMemoryError:
            result = "out of memory"
        print(f"{size:4} px, tiling {tiling!s:5}: {result}")
        hw.free()
