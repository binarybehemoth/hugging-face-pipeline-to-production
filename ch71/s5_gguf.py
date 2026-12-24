from collections import Counter

from gguf import GGUFReader

import lantern
from ch53.gguf import convert, quantize
from lantern.hw import Timer

merged = lantern.work("ch71/merged-1.7b")
bf16 = lantern.work("ch71/lantern-1.7b-bf16.gguf")
q4 = lantern.work("ch71/lantern-1.7b-q4_k_m.gguf")
with Timer() as t1:
    convert(merged, bf16, outtype="bf16",
            model_name="Lantern Assistant 1.7B")
with Timer() as t2:
    quantize(bf16, q4, "Q4_K_M")      # llama quantize, on the CPU
for path, t in ((bf16, t1), (q4, t2)):
    r = GGUFReader(path)
    n_bytes = sum(x.n_bytes for x in r.tensors)
    bits = 8 * n_bytes / sum(x.n_elements for x in r.tensors)
    print(f"{path.name:27} {path.stat().st_size / 2**20:6.0f} MiB"
          f" {bits:5.2f} bits {t.seconds:3.0f} s")
    types = Counter(x.tensor_type.name for x in r.tensors)
    print("   ", ", ".join(f"{k} {v}" for k, v in types.items()))
bf16.unlink()                         # keep only the 4-bit file
