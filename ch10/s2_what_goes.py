from huggingface_hub.utils import filter_repo_objects
from transformers import AutoModelForSequenceClassification

import lantern

run = lantern.work("ch10/training-run")
AutoModelForSequenceClassification.from_pretrained(
    "hf-internal-testing/tiny-random-bert").save_pretrained(run)
leftovers = {"checkpoint-10/model.safetensors": 361_660,
             "runs/events.out.tfevents": 9_000,
             "training_args.bin": 5_002, ".env": 21}
for name, size in leftovers.items():
    (run / name).parent.mkdir(exist_ok=True)
    (run / name).write_bytes(b"\0" * size)

files = sorted(p.relative_to(run).as_posix()
               for p in run.rglob("*") if p.is_file())
patterns = ["*.bin", "checkpoint-*", "runs/*", ".env"]
keep = list(filter_repo_objects(files, ignore_patterns=patterns))
for name in files:
    size = (run / name).stat().st_size
    print("send" if name in keep else "skip", f"{size:>9,}", name)
