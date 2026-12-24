from pathlib import Path

from huggingface_hub import snapshot_download

import lantern

R = "HuggingFaceTB/SmolLM2-135M-Instruct"
cache = lantern.work("ch09/cache/hub")


def plan(label, **patterns):
    files = snapshot_download(R, cache_dir=cache, dry_run=True,
                              **patterns)
    mb = sum(f.file_size for f in files) / 1e6
    print(f"{label:24} {len(files):2} files {mb:9,.2f} MB")


plan("the whole repository")
plan("weights and JSON files", ignore_patterns=["onnx/*"],
     allow_patterns=["*.safetensors", "*.json"])
plan("JSON files only", allow_patterns="*.json")

folder = snapshot_download(R, cache_dir=cache,
                           allow_patterns="*.json")
got = list(Path(folder).glob("*.json"))
size = sum(p.stat().st_size for p in got)
print(f"downloaded: {len(got)} JSON files, {size:,} bytes")
