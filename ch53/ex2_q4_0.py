"""Answer 2: the assistant quantized to Q4_0 (blocks of 32), next
to its "Q4_K_M" file."""
from collections import Counter

from gguf import GGUFReader

import lantern
from ch53.gguf import ensure_gguf, quantize

src = ensure_gguf("BF16")
q40 = quantize(src, lantern.work("ch53/lantern-assistant-q4_0.gguf"),
               "Q4_0")
for path in (q40, ensure_gguf("Q4_K_M")):
    r = GGUFReader(path)
    size = sum(t.n_bytes for t in r.tensors)
    n = sum(t.n_elements for t in r.tensors)
    types = Counter(t.tensor_type.name for t in r.tensors)
    print(f"{path.name}: {path.stat().st_size / 2**20:.1f} MiB,",
          f"{8 * size / n:.2f} bits, {dict(types)}")
