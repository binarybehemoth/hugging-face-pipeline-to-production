from collections import Counter

from gguf import GGUFReader
from huggingface_hub import hf_hub_download

path = hf_hub_download("HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
                       "smollm2-360m-instruct-q8_0.gguf")
r = GGUFReader(path)
f = r.fields                       # metadata: key -> ReaderField
for key in ["GGUF.version", "GGUF.kv_count", "general.file_type",
            "llama.block_count", "llama.embedding_length",
            "tokenizer.ggml.model", "tokenizer.ggml.pre"]:
    print(f"  {key:24} {f[key].contents()}")
print("tokens:", len(f["tokenizer.ggml.tokens"].data),
      "| chat template:", "tokenizer.chat_template" in f)
print(len(r.tensors), "tensors:", dict(Counter(
    t.tensor_type.name for t in r.tensors)))
t = r.tensors[0]
print(" ", t.name, t.tensor_type.name, [int(d) for d in t.shape],
      f"at byte {t.data_offset:,}")
size = sum(t.n_bytes for t in r.tensors)
n = sum(t.n_elements for t in r.tensors)
print(f"{size / 1e6:.1f} MB for {n:,} weights:",
      f"{8 * size / n:.2f} bits per weight")
