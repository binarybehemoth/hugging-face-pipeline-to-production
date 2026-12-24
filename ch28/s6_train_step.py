import torch
import torch.nn.functional as F
from diffusers import UNet2DConditionModel
from peft import LoraConfig

from lantern import hw

device = hw.device()
cap = hw.cap_gpu_memory()                  # raise instead of spilling
unet = UNet2DConditionModel.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", subfolder="unet",
    variant="fp16", dtype=torch.bfloat16)
unet.requires_grad_(False)                 # the base stays frozen
unet.add_adapter(LoraConfig(               # what the script adds
    r=4, lora_alpha=4, init_lora_weights="gaussian",
    target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
params = [p for p in unet.parameters() if p.requires_grad]
for p in params:
    p.data = p.data.float()                # LoRA in float32
print(f"trainable: {sum(p.numel() for p in params):,} parameters")
unet.to(device).enable_gradient_checkpointing()
optimizer = torch.optim.AdamW(params, lr=1e-4)


def step(z, t, text):
    noise = torch.randn_like(z)
    loss = F.mse_loss(unet(z, t, text).sample.float(), noise.float())
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()


for size, sliced in [(256, False), (512, False), (512, True)]:
    if sliced:
        unet.set_attention_slice("auto")
    z = torch.randn(1, 4, size // 8, size // 8, device=device,
                    dtype=torch.bfloat16)
    text = torch.randn(1, 77, 768, device=device, dtype=z.dtype)
    t = torch.randint(0, 1000, (1,), device=device)
    label = f"{size} px" + (", sliced" if sliced else "")
    try:
        step(z, t, text)                   # warm-up
        with hw.peak() as p:
            for _ in range(4):
                step(z, t, text)
        print(f"{label:14} {p.seconds / 4:.2f} s/step,"
              f" peak {p.gpu_mb:,.0f} MB of {cap:,.0f}")
    except torch.OutOfMemoryError:
        print(f"{label:14} out of memory (cap {cap:,.0f} MB)")
    hw.free()
