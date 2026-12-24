import torch

from ch28.common import lcm_pipeline, side_by_side
from lantern import hw, plots

device = hw.device()
pipe = lcm_pipeline().to(device)
pipe.load_lora_weights(
    "SedatAl/pixel-art-LoRa",
    weight_name="pytorch_lora_weights.safetensors",
    adapter_name="pixel")

prompt = "pixel art, a camping lantern glowing on a wooden table"
pictures = []
for weight in (0.0, 0.5, 1.0):
    pipe.set_adapters("pixel", adapter_weights=weight)
    generator = torch.Generator(device).manual_seed(3)
    with hw.peak() as p:
        out = pipe(prompt, num_inference_steps=6,
                   guidance_scale=1.6, generator=generator)
    pictures.append(out.images[0])
    print(f"pixel at {weight}: {p.seconds:.1f} s")
plots.save_image(side_by_side(pictures), 28, "lora-scale")
