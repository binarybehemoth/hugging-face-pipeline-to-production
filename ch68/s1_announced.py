import re
from collections import Counter
from pathlib import Path

import transformers
from packaging.version import Version

NOW = Version(transformers.__version__)
DUE = re.compile(r'removed (?:in|from|starting from) '
                 r'(?:version )?v?(\d+\.\d+)'
                 r'|@deprecate_kwarg\([^)]*?"v?(\d+\.\d+)[.\d]*"')
SKIP = ("modular_",       # templates of the model files, not run
        "deprecation.")   # the examples in the helper's docstring
due, files = Counter(), 0
for path in Path(transformers.__file__).parent.rglob("*.py"):
    if path.name.startswith(SKIP):
        continue
    found = DUE.findall(path.read_text(encoding="utf-8"))
    files += bool(found)
    due.update(a or b for a, b in found)
late = sum(n for v, n in due.items() if Version(v) <= NOW)
ahead = sorted((Version(v), n) for v, n in due.items()
               if Version(v) > NOW)
print(f"transformers {NOW}: {due.total():,} announced removals"
      f" in {files} files")
print("  ahead:", ", ".join(f"{v} x{n:,}" for v, n in ahead))
print(f"  overdue (due at {NOW} or before, still here): {late}")
