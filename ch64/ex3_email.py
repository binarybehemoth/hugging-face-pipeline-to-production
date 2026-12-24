"""Exercise 3: redact email addresses too, and stamp every message."""
import re

PATTERNS = [(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "<email>"),
            (r"\bLL-\d{5}\b", "LL-XXXXX"),
            (r"\b[A-Z]{2}\d{10}\b", "<tracking>")]


def redact(text):
    for pattern, label in PATTERNS:
        text = re.sub(pattern, label, text or "")
    return text


start = 1_766_000_000_000    # fixed; a harness uses time.time()
run = [{"role": "user", "content": "jo.doe+gear@example.com here:"
        " where is LL-48252?"},
       {"role": "tool", "content": '{"email": "colm.alvarez@'
        'example.com", "tracking": "PP3780546960"}'}]
for i, m in enumerate(run):
    msg = {"role": m["role"], "content": redact(m["content"]),
           "timestamp": start + 1000 * i}
    row = {"type": "message", "message": msg}    # one JSONL line
    print(row["message"]["timestamp"], msg["role"], msg["content"])
