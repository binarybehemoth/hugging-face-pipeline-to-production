import torch
from diffusers import DiffusionPipeline

from lantern import hw, plots

device = hw.device()
pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    variant="fp16", dtype=torch.bfloat16,
    safety_checker=None, requires_safety_checker=False).to(device)
print(type(pipe).__name__, "on", device, pipe.dtype)

prompt = ("studio product photo of a green two person camping"
          " tent on a plain light gray background, soft even"
          " light, centered, no text")
negative = "text, watermark, logo, blurry, hands, people"
generator = torch.Generator(device).manual_seed(7)
with hw.peak() as p:
    out = pipe(prompt, negative_prompt=negative,
               num_inference_steps=20, generator=generator)
image = out.images[0]
per_step = p.seconds / 20
print(image.size, f"{p.seconds:.0f} s, {per_step:.1f} s a step,",
      f"peak GPU {p.gpu_mb:,.0f} MB")
plots.save_image(image, 27, "first")
