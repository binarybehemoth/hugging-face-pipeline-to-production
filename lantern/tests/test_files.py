"""ASCII only, plain line ends, no '$' or '--' in the data, light import."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import lantern

PKG = Path(lantern.__file__).resolve().parent
HEAVY = ("torch", "transformers", "datasets", "numpy", "matplotlib",
         "sklearn", "PIL")


def test_ascii_and_line_ends():
    for p in sorted(PKG.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or \
                ".pytest_cache" in p.parts or p.suffix in (".wav", ".png"):
            continue
        raw = p.read_bytes()
        assert all(b < 128 for b in raw), p.name
        assert b"\r" not in raw, p.name


def test_data_has_no_dollar_or_double_hyphen():
    for p in sorted((PKG / "files").rglob("*.jsonl")):
        text = p.read_text(encoding="utf-8")
        assert "$" not in text, p.name
        for line in text.splitlines():
            rec = json.loads(line)
            flat = json.dumps(rec)
            assert "--" not in flat, (p.name, rec.get("id"))


def test_emails_are_example_com():
    import re
    for p in sorted((PKG / "files").rglob("*.jsonl")):
        for addr in re.findall(r"[\w.]+@[\w.]+\w",
                               p.read_text(encoding="utf-8")):
            assert addr.endswith(("@example.com", "larchandlantern.example")), addr


def test_import_is_light_and_fast():
    code = ("import time, sys; t = time.perf_counter(); import lantern, "
            "lantern.data, lantern.show; s = time.perf_counter() - t; "
            f"print(s); print([m for m in {HEAVY!r} if m in sys.modules])")
    best = None
    for _ in range(3):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, check=True).stdout.splitlines()
        assert out[1] == "[]", out[1]
        best = min(best or 9.0, float(out[0]))
    assert best < 0.1, best
