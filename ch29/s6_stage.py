from pathlib import Path

from huggingface_hub import snapshot_download

import lantern

repo = "Xenova/distilbert-base-uncased-finetuned-sst-2-english"
folder = Path(snapshot_download(
    repo, local_dir=lantern.work("ch29/models") / repo,
    allow_patterns=["config.json", "tokenizer*.json",
                    "onnx/model_quantized.onnx"]))
for f in sorted(folder.rglob("*")):
    if f.is_file() and ".cache" not in f.parts:
        rel = f.relative_to(folder).as_posix()
        print(f"{f.stat().st_size:>11,}  {rel}")
