import torch
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

from ch28.common import lcm_pipeline, side_by_side
from lantern import data, hw, plots

device = hw.device()
pipe = lcm_pipeline().to(device)
img2img = StableDiffusionImg2ImgPipeline.from_pipe(
    pipe, dtype=torch.bfloat16)           # the same weights
print("shared UNet:", img2img.unet is pipe.unet)

boot = Image.open(data.photos()[3]["path"]).convert("RGB")  # P-04
prompt = ("a pair of brown leather hiking boots on a rocky"
          " mountain trail, autumn leaves, morning light, photo")
pictures = [boot]
for strength in (0.3, 0.5, 0.8):
    generator = torch.Generator(device).manual_seed(4)
    with hw.peak() as p:
        out = img2img(prompt, image=boot, strength=strength,
                      num_inference_steps=8, guidance_scale=1.6,
                      generator=generator)
    pictures.append(out.images[0])
    print(f"strength {strength}: {img2img.num_timesteps} steps,"
          f" {p.seconds:4.1f} s")
plots.save_image(side_by_side(pictures), 28, "img2img")
