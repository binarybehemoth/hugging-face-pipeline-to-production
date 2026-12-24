import torch
from diffusers import DiffusionPipeline

from lantern import hw

device = hw.device()
pipe = DiffusionPipeline.from_pretrained(      # stays on the CPU
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    variant="fp16", dtype=torch.bfloat16,
    safety_checker=None, requires_safety_checker=False)
pipe.enable_attention_slicing()
prompt = "a green dome camping tent on a plain gray backdrop"

modes = {"model": pipe.enable_model_cpu_offload,
         "sequential": pipe.enable_sequential_cpu_offload}
for name, enable in modes.items():
    pipe.remove_all_hooks()               # undo the previous mode
    enable()                              # instead of .to(device)
    generator = torch.Generator(device).manual_seed(7)
    with hw.peak() as p:
        pipe(prompt, num_inference_steps=8, generator=generator)
    print(f"{name:10} offload: {p.seconds / 8:.1f} s/step,",
          f"peak GPU {p.gpu_mb:,.0f} MB")
