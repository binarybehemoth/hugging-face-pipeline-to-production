import numpy as np
import torch
from diffusers import DiffusionPipeline
from PIL import Image

from lantern import hw, plots

device = hw.device()
pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    variant="fp16", dtype=torch.float16,           # the trap
    safety_checker=None, requires_safety_checker=False).to(device)
prompt = ("studio product photo of a green two person camping"
          " tent on a plain light gray background, soft even"
          " light, centered, no text")
negative = "text, watermark, logo, blurry, hands, people"


def run(label):
    generator = torch.Generator(device).manual_seed(7)
    with hw.peak() as p:
        image = pipe(prompt, negative_prompt=negative,
                     generator=generator,
                     num_inference_steps=20).images[0]
    a = np.asarray(image)
    black = 100 * (a.max(axis=-1) < 8).mean()
    print(f"{label:16} {p.seconds / 20:4.1f} s/step,",
          f"peak {p.gpu_mb:5,.0f} MB, mean {a.mean():3.0f},",
          f"black {black:3.0f}%")
    return image


pair = Image.new("RGB", (1024, 512))
pair.paste(run("float16"), (0, 0))
pipe.to(torch.bfloat16)            # the same weights, recast
pipe.enable_attention_slicing()
pair.paste(run("bfloat16, sliced"), (512, 0))
plots.save_image(pair, 27, "float16-black")
