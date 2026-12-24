from huggingface_hub import snapshot_download

import lantern

R = "HuggingFaceTB/SmolLM2-135M-Instruct"
cache = lantern.work("ch09/cache/hub")

files = snapshot_download(R, cache_dir=cache, dry_run=True,
                          allow_patterns=["*.json",
                                          "onnx/model_q4.onnx"])
for f in files:
    if f.filename.startswith("onnx/"):
        print(f"{f.filename}: {f.file_size / 1e6:,.2f} MB")
total = sum(f.file_size for f in files) / 1e6
fetch = sum(f.file_size for f in files if f.will_download) / 1e6
print(f"{len(files)} files, {total:,.2f} MB in all,",
      f"{fetch:,.2f} MB still to download")
