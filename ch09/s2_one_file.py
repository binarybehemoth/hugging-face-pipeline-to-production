from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import (RemoteEntryNotFoundError,
                                    RevisionNotFoundError)

import lantern

R = "HuggingFaceTB/SmolLM2-135M-Instruct"
cache = lantern.work("ch09/cache/hub")       # a private cache

path = Path(hf_hub_download(R, "config.json", cache_dir=cache))
rel = path.relative_to(cache).parts
print(rel[0])
print("  " + "/".join(rel[1:]))

for name, rev in [("model.bin", "main"), ("config.json", "v2.0")]:
    try:
        hf_hub_download(R, name, revision=rev, cache_dir=cache)
    except (RemoteEntryNotFoundError, RevisionNotFoundError) as e:
        reason = str(e).splitlines()[2].split(" for url")[0]
        print(f"{type(e).__name__}: {reason}")
