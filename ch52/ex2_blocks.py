"""Answer to exercise 2: int4 error against block size (CPU)."""
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

path = hf_hub_download("HuggingFaceTB/SmolLM2-360M-Instruct",
                       "model.safetensors")
with safe_open(path, framework="pt") as f:
    W = f.get_tensor("model.layers.10.self_attn.q_proj.weight").float()


def affine(x, bits):
    lo, hi = x.amin(1, keepdim=True), x.amax(1, keepdim=True)
    s = (hi - lo) / (2**bits - 1)
    z = torch.round(-lo / s)
    q = torch.clamp(torch.round(x / s) + z, 0, 2**bits - 1)
    return s * (q - z)


for block in (16, 32, 64, 128, 256):
    x_hat = affine(W.reshape(-1, block), 4).view_as(W)
    err = ((x_hat - W).norm() / W.norm()).item()
    bits = 4 + 32 / block            # 16-bit scale + 16-bit zero point
    print(f"block {block:3}: error {err:.2%}, {bits:.3f} bits per weight")
# exercise 1 by code: int4 for a group from -0.30 to 0.45
lo, hi, x = -0.30, 0.45, 0.10
s = (hi - lo) / 15
z = round(-lo / s)
q = round(x / s) + z
print(f"s={s:.3f} z={z} q={q} x_hat={s * (q - z):.3f}")
