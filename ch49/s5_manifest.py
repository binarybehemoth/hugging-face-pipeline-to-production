import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import try_to_load_from_cache

import lantern
from ch38.router import MODEL_ID
from common import run

losses, trainer = run("manifest")
config = try_to_load_from_cache(MODEL_ID, "config.json")
tickets = lantern.data.tickets("train")[:500]
rows = json.dumps(tickets, sort_keys=True).encode()
gpu = torch.cuda.is_available()
summary = {
    "model": MODEL_ID,
    "revision": Path(config).parent.name,   # snapshots/<commit>
    "data_sha256": hashlib.sha256(rows).hexdigest()[:16],
    "python": platform.python_version(),
    **{p: version(p) for p in ("torch", "transformers")},
    "gpu": torch.cuda.get_device_name() if gpu else "none",
    "cuda": torch.version.cuda,
    "accuracy": trainer.state.log_history[-2]["eval_accuracy"],
}
out = Path(trainer.args.output_dir) / "run_manifest.json"
manifest = {**summary, "date": time.strftime("%Y-%m-%d"),
            "args": trainer.args.to_dict()}
out.write_text(json.dumps(manifest, indent=2, default=str))
lantern.show.kv(summary)
