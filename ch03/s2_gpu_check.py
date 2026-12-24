import time

import torch

print("torch", torch.__version__, "| CUDA", torch.version.cuda)
devices = ["cpu"]
if torch.cuda.is_available():            # False: CPU only
    free, total = torch.cuda.mem_get_info()
    print(torch.cuda.get_device_name(0), "| capability",
          torch.cuda.get_device_capability(0))
    print(f"GPU memory free: {free / 2**30:.1f} "
          f"of {total / 2**30:.1f} GB")
    print("built for:", " ".join(torch.cuda.get_arch_list()))
    devices.append("cuda")

a = torch.randn(2048, 2048)
for device in devices:
    x = a.to(device)
    x @ x                                # warm-up run
    if device == "cuda":
        torch.cuda.synchronize()         # wait for the GPU
    start = time.perf_counter()
    for _ in range(10):
        y = x @ x
    if device == "cuda":
        torch.cuda.synchronize()
    sec = (time.perf_counter() - start) / 10
    print(f"{device:4} {sec * 1000:5.1f} ms per product, "
          f"{2 * 2048**3 / sec / 1e12:.2f} TFLOP/s")
