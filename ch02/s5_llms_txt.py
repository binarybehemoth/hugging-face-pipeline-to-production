import inspect
from pathlib import Path

import httpx
import transformers

from lantern import show

URL = "https://huggingface.co/docs/transformers/v5.27.0/llms.txt"
index = httpx.get(URL, timeout=30, follow_redirects=True).text
pages, section = {}, None
for line in index.splitlines():
    if line.startswith("## "):
        section = line[3:]
        pages[section] = 0
    elif section and line.lstrip().startswith("- ["):
        pages[section] += 1         # a page is one link
print(f"llms.txt: {len(index.encode()):,} bytes, "
      f"{sum(pages.values())} pages")
show.say(", ".join(f"{k} {n}" for k, n in pages.items()))
src = Path(inspect.getsourcefile(transformers.pipeline))
print("installed:", transformers.__version__)
print("pipeline() source:",
      src.relative_to(src.parents[2]).as_posix())
