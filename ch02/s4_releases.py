import statistics
from datetime import date

import httpx

URL = "https://pypi.org/pypi/transformers/json"
CUTOFF = "2026-12-20"               # the day this was checked
releases = httpx.get(URL, timeout=60).json()["releases"]
day = {v: min(f["upload_time_iso_8601"][:10] for f in files)
       for v, files in releases.items() if files}
v5 = sorted((d, v) for v, d in day.items() if d <= CUTOFF and
            v.startswith("5.") and v.replace(".", "").isdigit())
minors = {}                         # "5.4" -> its first day
for d, v in v5:
    minors.setdefault(v.rsplit(".", 1)[0], date.fromisoformat(d))
first = list(minors.values())
gaps = [(b - a).days for a, b in zip(first, first[1:])]
print(f"{len(v5)} releases: {len(minors)} minor versions, "
      f"{len(v5) - len(minors)} patches")
(d0, v0), (d1, v1) = v5[0], v5[-1]
print(f"from {v0} on {d0} to {v1} on {d1}")
print(f"days between minors: min {min(gaps)}, "
      f"median {statistics.median(gaps)}, max {max(gaps)}")
