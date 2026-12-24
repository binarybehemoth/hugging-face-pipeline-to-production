"""Answer 3: generation speed of the 16-bit SmolLM2-1.7B file against
the number of its 24 layers on the GTX 1650 (ch53.gguf.bench)."""
import lantern
from ch53.gguf import bench
from lantern import show

path = lantern.work("ch53/smollm2-1.7b-bf16.gguf")
rows = []
for ngl in (0, 4, 8, 12, 16):
    prompt, gen = bench(path, ngl=ngl, n_gen=32)
    rows.append({"layers on GPU": ngl,
                 "prompt/s": prompt["tokens_per_s"],
                 "generate/s": gen["tokens_per_s"]})
show.table(rows, floats=1)
