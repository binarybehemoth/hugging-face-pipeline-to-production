from collections import Counter

from gguf import GGUFReader
from huggingface_hub import snapshot_download

import lantern
from ch46.assistant import ensure_assistant
from ch53.gguf import convert, quantize
from lantern.hw import Timer


def describe(path, seconds):
    """Size, bits per weight and tensor types of a GGUF file."""
    r = GGUFReader(path)
    size = sum(t.n_bytes for t in r.tensors)
    n = sum(t.n_elements for t in r.tensors)
    mib = path.stat().st_size / 2**20
    print(f"{path.name:30} {mib:6.1f} MiB",
          f"{8 * size / n:5.2f} bits {seconds:4.0f} s")
    types = Counter(t.tensor_type.name for t in r.tensors)
    print("   ", r.fields["general.name"].contents() + ":",
          ", ".join(f"{k} {v}" for k, v in types.items()))


jobs = [("lantern-assistant", ensure_assistant(),
         "Lantern Assistant", ["Q8_0", "Q4_K_M"]),
        ("smollm2-1.7b",
         snapshot_download("HuggingFaceTB/SmolLM2-1.7B-Instruct",
                           allow_patterns=["*.json", "*.txt",
                                           "*.safetensors"]),
         "SmolLM2 1.7B Instruct", ["Q4_K_M"])]
for stem, folder, name, quants in jobs:
    bf16 = lantern.work(f"ch53/{stem}-bf16.gguf")
    with Timer() as t:
        convert(folder, bf16, outtype="bf16", model_name=name)
    describe(bf16, t.seconds)
    for quant in quants:
        out = lantern.work(f"ch53/{stem}-{quant.lower()}.gguf")
        with Timer() as t:
            quantize(bf16, out, quant)
        describe(out, t.seconds)
