import numpy as np
import torch
from diffusers import DiffusionPipeline
from PIL import Image

from lantern import hw, plots

device = hw.device()
pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    variant="fp16", dtype=torch.bfloat16,
    safety_checker=None, requires_safety_checker=False).to(device)
pipe.enable_attention_slicing()           # fits in 4 GB (27.6.3)
prompt = ("studio product photo of a green two person camping"
          " tent on a plain light gray background, soft even"
          " light, centered, no text")
negative = "text, watermark, logo, blurry, hands, people"


def make(steps, guidance, seed=7, on=device):
    generator = torch.Generator(on).manual_seed(seed)
    return pipe(prompt, negative_prompt=negative,
                generator=generator, num_inference_steps=steps,
                guidance_scale=guidance).images[0]


strip = Image.new("RGB", (4 * 512, 512))
cells = [(8, 1.5), (8, 7.5), (20, 1.5), (20, 7.5)]
for i, (n, g) in enumerate(cells):
    with hw.Timer() as t:
        strip.paste(make(n, g), (512 * i, 0))
    print(f"{n:2} steps, guidance {g}: {t.seconds:4.1f} s")
plots.save_image(strip, 27, "steps-guidance")

again = np.asarray(make(8, 7.5))          # seed 7 once more
first = np.asarray(strip.crop((512, 0, 1024, 512)))
on_cpu = np.asarray(make(8, 7.5, on="cpu")).astype(int)
print("same seed, same generator:", np.array_equal(again, first))
print("same seed, CPU generator: mean pixel difference",
      round(float(np.abs(on_cpu - again).mean()), 1))
