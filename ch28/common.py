import torch
from diffusers import DiffusionPipeline, LCMScheduler


def lcm_pipeline():                 # the setting of 27.5.2
    pipe = DiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        variant="fp16", dtype=torch.bfloat16,
        safety_checker=None, requires_safety_checker=False)
    pipe.load_lora_weights(
        "latent-consistency/lcm-lora-sdv1-5",
        weight_name="pytorch_lora_weights.safetensors")
    pipe.fuse_lora()
    pipe.unload_lora_weights()      # keep only the fused weights
    pipe.scheduler = LCMScheduler.from_config(
        pipe.scheduler.config)
    pipe.enable_attention_slicing()
    return pipe


def side_by_side(images, height=256):
    """One strip of pictures for a figure."""
    from PIL import Image
    small = [im.resize((height * im.width // im.height, height))
             for im in images]
    strip = Image.new("RGB", (sum(im.width for im in small), height))
    x = 0
    for im in small:
        strip.paste(im.convert("RGB"), (x, 0))
        x += im.width
    return strip
