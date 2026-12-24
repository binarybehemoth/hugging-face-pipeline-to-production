"""Figure 52.1: error of one weight matrix against bits per weight."""
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from lantern import plots

path = hf_hub_download("HuggingFaceTB/SmolLM2-360M-Instruct",
                       "model.safetensors")
with safe_open(path, framework="pt") as f:
    W = f.get_tensor("model.layers.10.self_attn.q_proj.weight")
W = W.float()


def affine(x, bits):
    lo, hi = x.amin(1, keepdim=True), x.amax(1, keepdim=True)
    s = (hi - lo) / (2**bits - 1)
    z = torch.round(-lo / s)
    q = torch.clamp(torch.round(x / s) + z, 0, 2**bits - 1)
    return s * (q - z)


bits = [2, 3, 4, 5, 6, 7, 8]
series = {}
for name, shape in [("one scale per tensor", (1, -1)),
                    ("one scale per row", W.shape),
                    ("one scale per block of 64", (-1, 64))]:
    errs = []
    for b in bits:
        x_hat = affine(W.reshape(shape), b).view_as(W)
        errs.append(100 * ((x_hat - W).norm() / W.norm()).item())
    series[name] = errs
    print(name, [round(e, 2) for e in errs])

plots.style()
fig, ax = plots.fig(height=2.3)
plots.lines(ax, bits, series, labels="legend")
ax.set_yscale("log")
ax.set_ylim(0.4, 150)
ax.set_xlabel("bits per weight")
ax.set_ylabel("relative error (%)")
ax.set_xticks(bits)
ax.set_yticks([1, 10, 100])
ax.set_yticklabels(["1", "10", "100"])
plots.save(fig, 52, "error-bits")
