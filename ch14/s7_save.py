from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern
from lantern import show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
model = AutoModelForCausalLM.from_pretrained(repo)
folder = lantern.work("ch14/smol-135m")
model.save_pretrained(folder)
AutoTokenizer.from_pretrained(repo).save_pretrained(folder)
show.say(", ".join(f"{f.name} {show.size(f.stat().st_size)}"
                   for f in sorted(folder.iterdir())))
again = AutoModelForCausalLM.from_pretrained(folder)
print("reloaded:", again.dtype, f"{again.num_parameters():,}")

shards = lantern.work("ch14/smol-135m-shards")
model.save_pretrained(shards, max_shard_size="100MB")
show.say(", ".join(f"{f.name} {show.size(f.stat().st_size)}"
                   for f in sorted(shards.iterdir())))
