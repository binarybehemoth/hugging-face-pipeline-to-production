import numpy as np
import torch
from diffusers import DiffusionPipeline, LCMScheduler

from lantern import hw

device = hw.device()
pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    variant="fp16", dtype=torch.bfloat16,
    safety_checker=None, requires_safety_checker=False).to(device)
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe.enable_attention_slicing()
LCM = "latent-consistency/lcm-lora-sdv1-5"
PIXEL = "SedatAl/pixel-art-LoRa"
W = "pytorch_lora_weights.safetensors"


def run(label):
    generator = torch.Generator(device).manual_seed(3)
    with hw.Timer() as t:
        out = pipe("pixel art, a camping lantern glowing on a table",
                   num_inference_steps=6, guidance_scale=1.6,
                   generator=generator)
    print(f"{label}: {t.seconds:.1f} s")
    return np.asarray(out.images[0], dtype=float)


for name, repo in (("lcm", LCM), ("pixel", PIXEL)):
    pipe.load_lora_weights(repo, weight_name=W, adapter_name=name)
pipe.set_adapters(["lcm", "pixel"], adapter_weights=[1.0, 0.8])
separate = run("two adapters, separate")
pipe.fuse_lora(adapter_names=["lcm", "pixel"])
fused = run("both fused into the UNet")
diff = np.abs(fused - separate).mean()
print(f"fused vs separate: {diff:.1f} levels of 255")
pipe.unfuse_lora()
pipe.unload_lora_weights()                 # all adapters gone

pipe.enable_lora_hotswap(target_rank=64)   # before the first load
pipe.load_lora_weights(LCM, weight_name=W, adapter_name="slot")
with hw.Timer() as t:
    pipe.load_lora_weights(PIXEL, weight_name=W,
                           adapter_name="slot", hotswap=True)
print(f"hot-swap {t.seconds:.2f} s:", pipe.get_list_adapters())
