# Exercise 1: guidance 1.0 skips the negative pass (twice as fast, negative prompt ignored).
import numpy as np
import torch
from diffusers import DiffusionPipeline

from lantern import hw

device = hw.device()
pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    variant="fp16", dtype=torch.bfloat16,
    safety_checker=None, requires_safety_checker=False).to(device)
pipe.enable_attention_slicing()
prompt = ("studio product photo of a green two person camping"
          " tent on a plain light gray background, soft even"
          " light, centered, no text")
images = {}
for guidance in (1.0, 7.5):
    for negative in ("text, watermark, logo, blurry, hands, people", None):
        generator = torch.Generator(device).manual_seed(7)
        with hw.Timer() as t:
            out = pipe(prompt, negative_prompt=negative, generator=generator,
                       num_inference_steps=20, guidance_scale=guidance)
        images[guidance, negative is None] = np.asarray(out.images[0])
        print(f"guidance {guidance}, negative prompt {negative is not None}:"
              f" {t.seconds / 20:.2f} s a step")
for guidance in (1.0, 7.5):
    same = np.array_equal(images[guidance, False], images[guidance, True])
    print(f"guidance {guidance}: with and without the negative prompt identical: {same}")
