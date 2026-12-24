import re
from collections import Counter
from pathlib import Path

import transformers

TARGET = "5.29"
DUE = re.compile(r'removed (?:in|from|starting from) '
                 r'(?:version )?v?(\d+\.\d+)'
                 r'|@deprecate_kwarg\([^)]*?"v?(\d+\.\d+)[.\d]*"')
SKIP = ("modular_", "deprecation.")
root = Path(transformers.__file__).parent
per_file = Counter()
for path in root.rglob("*.py"):
    if path.name.startswith(SKIP):
        continue
    found = DUE.findall(path.read_text(encoding="utf-8"))
    n = sum((a or b) == TARGET for a, b in found)
    if n:
        per_file[path.relative_to(root).as_posix()] = n
print(f"due in {TARGET}: {per_file.total()} sites"
      f" in {len(per_file)} files")
for name, n in sorted(per_file.items()):
    print(f"{n:3}  {name}")
