import bitsandbytes.functional as bnbf
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from lantern import show

path = hf_hub_download("HuggingFaceTB/SmolLM2-360M-Instruct",
                       "model.safetensors")       # from the cache
with safe_open(path, framework="pt") as f:
    W = f.get_tensor("model.layers.10.self_attn.q_proj.weight")
W = W.float()
print(f"{tuple(W.shape)}: min {W.min():.2f}, max {W.max():.2f},"
      f" std {W.std():.3f}")


def affine(x, bits):                    # one scale per row of x
    lo, hi = x.amin(1, keepdim=True), x.amax(1, keepdim=True)
    s = (hi - lo) / (2**bits - 1)       # the scale
    z = torch.round(-lo / s)            # the zero point
    q = torch.clamp(torch.round(x / s) + z, 0, 2**bits - 1)
    return s * (q - z)                  # x_hat

def error(x_hat):                       # relative, in percent
    return f"{((x_hat - W).norm() / W.norm()).item():.2%}"

groups = {"tensor": (1, -1), "row": W.shape,
          "block of 64": (-1, 64)}
rows = []
for bits in (8, 4):
    for name, shape in groups.items():
        x_hat = affine(W.reshape(shape), bits).view_as(W)
        rows.append([f"int{bits}", name, error(x_hat)])
for kind in ("nf4", "fp4"):                       # bitsandbytes
    codes, state = bnbf.quantize_4bit(W, blocksize=64,
                                      quant_type=kind)
    rows.append([kind, "block of 64",
                 error(bnbf.dequantize_4bit(codes, state))])
show.table(rows, headers=["type", "one scale per", "error"])

W[0, 0] = 40 * W.abs().max()                      # one outlier
for name in ("tensor", "block of 64"):
    x_hat = affine(W.reshape(groups[name]), 8).view_as(W)
    print(f"int8, one scale per {name}, one outlier:"
          f" {error(x_hat)}")
