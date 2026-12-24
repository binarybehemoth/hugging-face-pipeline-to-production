import logging
import tempfile
from pathlib import Path

import lantern

lines = []                         # one line per HTTP request
handler = logging.Handler()
handler.emit = lambda record: lines.append(record.getMessage())
logging.getLogger("httpx2").addHandler(handler)
logging.getLogger("httpx2").setLevel(logging.INFO)

from transformers import AutoModel, AutoTokenizer  # noqa: E402

REPO = "hf-internal-testing/tiny-random-bert"


def trace(label, loader, cache, **kwargs):
    lines.clear()
    loader.from_pretrained(REPO, cache_dir=cache, **kwargs)
    absent = [ln for ln in lines if ln.endswith('Not Found"')]
    print(f"{label:26} requests: {len(lines):2},",
          f"not found: {len(absent)}")


work = lantern.work("ch09/cache")
with tempfile.TemporaryDirectory(dir=work,
                                 ignore_cleanup_errors=True) as c:
    trace("tokenizer, empty cache", AutoTokenizer, c)
    trace("model, empty cache", AutoModel, c)
    trace("tokenizer, cached", AutoTokenizer, c)
    trace("model, cached", AutoModel, c)
    trace("model, local_files_only", AutoModel, c,
          local_files_only=True)
    ref = Path(c, "models--hf-internal-testing--tiny-random-bert",
               "refs", "main")
    commit = ref.read_text()                 # 40 hex characters
    trace("model, revision=<commit>", AutoModel, c,
          revision=commit)
