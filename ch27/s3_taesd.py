import numpy as np
import torch
from diffusers import AutoencoderTiny, DiffusionPipeline
from PIL import Image

from lantern import data, hw

pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", variant="fp16",
    safety_checker=None, requires_safety_checker=False)
kl = pipe.vae                                    # the original
pipe.vae = AutoencoderTiny.from_pretrained("madebyollin/taesd")

photo = Image.open(data.photos()[0]["path"]).convert("RGB")
x = torch.tensor(np.asarray(photo)).permute(2, 0, 1)[None]
x = x / 127.5 - 1                       # pixels in [-1, 1]
with torch.no_grad():
    z = kl.encode(x).latent_dist.mean * kl.config.scaling_factor
    for vae in (kl, pipe.vae):
        with hw.Timer() as t:
            y = vae.decode(z / vae.config.scaling_factor).sample
        mse = ((y.clamp(-1, 1) - x) / 2).pow(2).mean()
        psnr = -10 * mse.log10()
        n = sum(p.numel() for p in vae.parameters()) / 1e6
        print(f"{type(vae).__name__:16} {n:5.1f}M, decode"
              f" {t.seconds:4.1f} s, PSNR {psnr:.1f} dB")
