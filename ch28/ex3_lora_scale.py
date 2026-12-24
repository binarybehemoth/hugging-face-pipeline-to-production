import numpy as np
import torch

from ch28.common import lcm_pipeline, side_by_side
from lantern import hw, work

device = hw.device()
pipe = lcm_pipeline().to(device)
pipe.load_lora_weights(
    "SedatAl/pixel-art-LoRa",
    weight_name="pytorch_lora_weights.safetensors",
    adapter_name="pixel")
prompt = "pixel art, a camping lantern glowing on a wooden table"
pictures = []
for weight in (0.3, 1.0, 1.2):
    pipe.set_adapters("pixel", adapter_weights=weight)
    generator = torch.Generator(device).manual_seed(3)
    image = pipe(prompt, num_inference_steps=6, guidance_scale=1.6,
                 generator=generator).images[0]
    pictures.append(image)
    small = np.asarray(image.resize((64, 64))).reshape(-1, 3)
    colors = len(np.unique(small, axis=0))
    print(f"pixel at {weight}: {colors} colors in a 64 x 64 copy")
side_by_side(pictures).save(work("ch28/ex3_lora_scale.png"))
