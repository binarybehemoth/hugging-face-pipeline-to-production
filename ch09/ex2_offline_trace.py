import logging
import os
import tempfile

os.environ["HF_HUB_OFFLINE"] = "1"           # before the imports

import lantern  # noqa: E402

lines = []
handler = logging.Handler()
handler.emit = lambda record: lines.append(record.getMessage())
logging.getLogger("httpx2").addHandler(handler)
logging.getLogger("httpx2").setLevel(logging.INFO)

from transformers import AutoModel, AutoTokenizer  # noqa: E402

REPO = "hf-internal-testing/tiny-random-bert"


def trace(label, loader, cache):
    lines.clear()
    try:
        loader.from_pretrained(REPO, cache_dir=cache)
        result = "loaded"
    except OSError as e:
        result = type(e).__name__
    print(f"{label:26} requests: {len(lines)}, {result}")


filled = lantern.work("ch09/cache/hub")       # the cache of 9.3
trace("tokenizer, cache of 9.3", AutoTokenizer, filled)
trace("model, cache of 9.3", AutoModel, filled)
with tempfile.TemporaryDirectory(dir=lantern.work("ch09/cache"),
                                 ignore_cleanup_errors=True) as c:
    trace("tokenizer, empty cache", AutoTokenizer, c)
    trace("model, empty cache", AutoModel, c)
