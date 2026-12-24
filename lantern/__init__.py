"""lantern: the companion package of "Hugging Face from Pipeline to
Production". It supplies only what the libraries do not:

    lantern.data    the data of the shop Larch & Lantern (files)
    lantern.show    printing inside the book's 66 columns
    lantern.hw      device, peak memory and timing helpers
    lantern.plots   the house style for charts (matplotlib)
    lantern.shop    the shop's orders and four tools for tool calling
    lantern.work()  the folder where every program puts its output

It never wraps a Hugging Face API, never downloads anything and needs
no network. Importing it imports nothing heavy.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

__version__ = "1.0"

__all__ = ["__version__", "work"]


def work(name: str = "") -> Path:
    """The path <code root>/work/<name> for what a program produces.

    <code root> is the folder that holds the lantern package; the
    environment variable LANTERN_WORK replaces <code root>/work.
    name may use forward slashes ("ch38/ticket-router"). The parent
    folders are created, and the folder itself when name has no file
    extension (a dot inside a model name such as "bge-small-en-v1.5"
    is not one); nothing is ever deleted.

        out = lantern.work("ch38/ticket-router")   # a folder
        f = lantern.work("ch12/scores.json")       # a file path
    """
    root = _work_root()
    parts = [p for p in str(name).replace("\\", "/").split("/") if p]
    if any(p == ".." for p in parts):
        raise ValueError(f"work(): {name!r} must stay inside the "
                         "work folder (no '..')")
    target = root.joinpath(*parts) if parts else root
    # a file extension is a dot, a letter and up to seven letters or digits (".json", ".pt"); a dot in a
    # model name ("bge-small-en-v1.5", "Qwen3-0.6B") does not make a file
    if parts and re.fullmatch(r"\.[A-Za-z][A-Za-z0-9]{0,7}", Path(parts[-1]).suffix or ""):
        target.parent.mkdir(parents=True, exist_ok=True)
    else:
        target.mkdir(parents=True, exist_ok=True)
    return target


def _work_root() -> Path:
    """LANTERN_WORK, or the folder work next to the lantern package."""
    env = os.environ.get("LANTERN_WORK")
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parent.parent / "work"


def __getattr__(name: str):
    # lantern.data, lantern.show, ... load on first use
    if name in ("data", "show", "hw", "plots", "shop"):
        import importlib
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module 'lantern' has no attribute {name!r}")
