import re

from lantern import data, show

PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "phone": r"\(?\b\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b",
    "order": r"\b(?i:LL)-\d{5}\b",
    "tracking": r"\b[A-Z]{2}\d{10}\b",
    "name": r"(?i:thanks|cheers|regards|thank you),? [A-Z]\w+$",
}
rows = []
for split in ("train", "validation", "test"):
    texts = [t["text"] for t in data.tickets(split)]
    row = {"split": split, "rows": len(texts)}
    for kind, pattern in PATTERNS.items():
        hits = [t for t in texts if re.search(pattern, t, re.M)]
        row[kind] = len(hits)
    rows.append(row)
show.table(rows)
