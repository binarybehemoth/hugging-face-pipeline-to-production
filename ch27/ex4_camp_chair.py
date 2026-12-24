# Exercise 4 (challenge): another product on a plain backdrop in six LCM steps; four seeds, look at each.
import torch
from diffusers import DiffusionPipeline, LCMScheduler
from PIL import Image

import lantern
from lantern import hw

device = hw.device()
pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    variant="fp16", dtype=torch.bfloat16,
    safety_checker=None, requires_safety_checker=False)
pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5",
                       weight_name="pytorch_lora_weights.safetensors")
pipe.fuse_lora()
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(device)
pipe.enable_attention_slicing()
style = ("isolated on a plain light gray seamless studio backdrop, product photography, "
         "centered, whole product visible, sharp focus, white catalog background, no scenery")
prompt = "a green folding camping chair with a black steel frame, " + style
negative = ("text, letters, words, watermark, logo, label, person, hands, face, forest, trees, "
            "grass, outdoors, landscape, sky, mountains, campsite, cluttered background, blurry, "
            "low quality, border, frame, studio lamp, softbox, tripod, photography equipment, "
            "model, mannequin, body, arms, legs, skin, portrait, wearing, sitting")
strip = Image.new("RGB", (4 * 512, 512))
for i, seed in enumerate((1, 2, 3, 4)):
    generator = torch.Generator(device).manual_seed(seed)
    with hw.Timer() as t:
        img = pipe(prompt, negative_prompt=negative, num_inference_steps=6,
                   guidance_scale=1.6, generator=generator).images[0]
    strip.paste(img, (512 * i, 0))
    print(f"seed {seed}: {t.seconds:.1f} s")
strip.save(str(lantern.work("ch27/ex4_chair_strip.png")))
print("saved work/ch27/ex4_chair_strip.png")
