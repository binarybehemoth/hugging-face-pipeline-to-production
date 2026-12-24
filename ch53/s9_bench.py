import json

from huggingface_hub import hf_hub_download

import lantern
from ch53.gguf import bench
from lantern import show

work = lantern.work("ch53")              # the files of 53.7.2
files = [("360M Q8_0", hf_hub_download(
              "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
              "smollm2-360m-instruct-q8_0.gguf"), 99),
         ("360M Q4_K_M", work / "lantern-assistant-q4_k_m.gguf",
          99),
         ("1.7B Q4_K_M", work / "smollm2-1.7b-q4_k_m.gguf", 99),
         ("1.7B BF16", work / "smollm2-1.7b-bf16.gguf", 16)]
rows = []
for name, path, layers in files:
    for ngl in (0, layers):              # 0 = the CPU alone
        prompt, gen = bench(path, ngl=ngl, n_prompt=256, n_gen=64)
        rows.append({"file": name,
                     "where": f"GPU -ngl {ngl}" if ngl else "CPU",
                     "prompt/s": prompt["tokens_per_s"],
                     "generate/s": gen["tokens_per_s"]})
show.table(rows, floats=1)
lantern.work("ch53/bench.json").write_text(json.dumps(rows))
