"""Answer 1: bits per weight of the assistant's Q4_K_M file, from
the tensor types and gguf.GGML_QUANT_SIZES."""
from collections import Counter

import gguf
from gguf import GGUFReader

from ch53.gguf import ensure_gguf

r = GGUFReader(ensure_gguf("Q4_K_M"))
bits, weights = 0, 0
types = Counter()
for t in r.tensors:
    block, nbytes = gguf.GGML_QUANT_SIZES[t.tensor_type]
    n = int(t.n_elements)
    types[t.tensor_type.name] += n
    bits += 8 * nbytes * n // block
    weights += n
for name, n in types.most_common():
    print(f"{name:5} {n / weights:6.1%} of the weights")
print(f"{bits / weights:.2f} bits per weight")
