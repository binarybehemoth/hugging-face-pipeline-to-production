import torch
from diffusers import DiffusionPipeline
from PIL import Image

from lantern import data, hw, plots, show

device = hw.device()
pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    variant="fp16", dtype=torch.bfloat16,
    safety_checker=None, requires_safety_checker=False).to(device)
pipe.enable_attention_slicing()

prompt = data.photos()[0]["prompt"]       # the words behind P-01
base = "text, watermark, logo, blurry, hands, people"
scene = (base + ", forest, trees, grass, outdoors, landscape,"
         " sky, campsite")
lamps = (scene + ", studio lamp, softbox, tripod,"
         " photography equipment")
tries = [(base, 7), (scene, 7), (lamps, 7), (lamps, 8)]
strip = Image.new("RGB", (4 * 512, 512))
for i, (negative, seed) in enumerate(tries):
    generator = torch.Generator(device).manual_seed(seed)
    image = pipe(prompt, negative_prompt=negative,
                 generator=generator, num_inference_steps=20)
    strip.paste(image.images[0], (512 * i, 0))
show.say("prompt: " + prompt)
plots.save_image(strip, 27, "negative-prompts")
