"""Chapter 73: the ticket router's page as a static Space folder."""
import shutil
from pathlib import Path

from huggingface_hub import SpaceCard, SpaceCardData

import lantern
from ch54.export import ensure_onnx

CODE = Path(__file__).resolve().parents[1]
WEB = CODE / "js" / "ch73" / "web"         # index.html and app.js
NODE = CODE / "js" / "node_modules"        # after `npm install`
LIB = {"transformers.min.js": "@huggingface/transformers/dist",
       "ort-wasm-simd-threaded.mjs": "onnxruntime-web/dist",
       "ort-wasm-simd-threaded.wasm": "onnxruntime-web/dist"}
REPO = "your-name/ticket-router-onnx"
MODEL = ["config.json", "tokenizer.json", "tokenizer_config.json",
         "onnx/model_quantized.onnx"]


def copy(src, dst):
    """Copy a file unless an identical-looking copy is there."""
    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise FileNotFoundError(f"{src} is missing (for lib/ files"
                                " run `npm install` in code/js)")
    if (dst.exists() and dst.stat().st_size == src.stat().st_size
            and dst.stat().st_mtime >= src.stat().st_mtime):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def write_card(folder):
    about = "Routes a support ticket in your browser"
    data = SpaceCardData(
        title="Ticket Router Demo", sdk="static",
        app_file="index.html", license="apache-2.0",
        models=[REPO], short_description=about,
        colorFrom="gray", colorTo="blue")
    card = SpaceCard.from_template(
        data, template_str="---\n{{ card_data }}\n---\n")
    card.save(Path(folder) / "README.md")


def build_static_space(folder) -> Path:
    folder = Path(folder)
    for name in ("index.html", "app.js"):
        copy(WEB / name, folder / name)
    for name, where in LIB.items():
        copy(NODE / where / name, folder / "lib" / name)
    onnx = ensure_onnx()                      # Chapter 54's folder
    for name in MODEL:
        copy(onnx / name, folder / "models" / REPO / name)
    write_card(folder)
    return folder


def ensure_static_space() -> Path:
    """The static Space folder; builds or refreshes what changed."""
    folder = lantern.work("ch73/ticket-router-demo")
    if not (folder / "README.md").exists():
        print("building ch73/ticket-router-demo: a few seconds")
    return build_static_space(folder)
