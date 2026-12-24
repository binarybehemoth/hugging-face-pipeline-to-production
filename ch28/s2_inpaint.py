import torch
from diffusers import StableDiffusionInpaintPipeline
from PIL import Image, ImageDraw

from ch28.common import lcm_pipeline, side_by_side
from lantern import data, hw, plots

device = hw.device()
pipe = lcm_pipeline().to(device)
inpaint = StableDiffusionInpaintPipeline.from_pipe(
    pipe, dtype=torch.bfloat16)
print("UNet input channels:", inpaint.unet.config.in_channels)

lamp = Image.open(data.photos()[15]["path"]).convert("RGB")
mask = Image.new("L", lamp.size, 0)              # black: keep
ImageDraw.Draw(mask).rectangle((30, 250, 215, 470), fill=255)
white = Image.new("RGB", lamp.size, "white")
pictures = [Image.composite(white, lamp, mask)]  # what is masked
prompt = "a blue enamel camping mug on a table, product photo"
for seed in (1, 2, 3):
    generator = torch.Generator(device).manual_seed(seed)
    with hw.peak() as p:
        out = inpaint(prompt, image=lamp, mask_image=mask,
                      num_inference_steps=6, guidance_scale=1.6,
                      generator=generator)
    pictures.append(out.images[0])
    print(f"seed {seed}: {p.seconds:.1f} s,"
          f" peak {p.gpu_mb:,.0f} MB")
plots.save_image(side_by_side(pictures), 28, "inpaint")
