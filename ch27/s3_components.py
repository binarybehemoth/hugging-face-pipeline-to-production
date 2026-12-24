from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", variant="fp16",
    safety_checker=None, requires_safety_checker=False)
for name, part in pipe.components.items():
    weights = getattr(part, "parameters", list)()   # none: []
    n = sum(t.numel() for t in weights)
    size = f"{n / 1e6:6.1f}M" if n else ""
    kind = type(part).__name__.replace("NoneType", "None")
    print(f"{name:18} {kind:21} {size}")
u, s = pipe.unet.config, pipe.scheduler.config
print("unet: latent", u.sample_size, "x", u.sample_size, "x",
      u.in_channels, "| text width", u.cross_attention_dim)
print("scheduler:", s.num_train_timesteps, "training steps,",
      len(pipe.scheduler.compatibles), "compatible schedulers")
