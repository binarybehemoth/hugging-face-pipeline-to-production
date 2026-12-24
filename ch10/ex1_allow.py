from huggingface_hub.utils import filter_repo_objects

import lantern

run = lantern.work("ch10/training-run")   # built by s2_what_goes.py
files = sorted(p.relative_to(run).as_posix()
               for p in run.rglob("*") if p.is_file())
keep = list(filter_repo_objects(
    files, allow_patterns=["*.safetensors", "*.json"]))
for name in files:
    print("send" if name in keep else "skip", name)
