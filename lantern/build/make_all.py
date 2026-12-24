"""Rebuild every data file of lantern/files and write files/STATS.json.

    python make_all.py

Order: orders (make_orders.py), tickets (make_tickets.py), entities
(make_entities.py), the question-answer pairs, conversations and gold
questions (make_chats.py, from the hand-written qa_source/ and
chat_source/ and checked by check_source.py), preference pairs
(make_preferences.py), tool calls (make_tool_calls.py). Everything is
seeded, so a rebuild gives byte-identical files. The handbook and the
catalog (files/handbook, files/products.csv) are copied as written.
Needs scikit-learn for the ticket baselines; nothing else beyond the
standard library.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

from lantern import data  # noqa: E402
import check_source  # noqa: E402
import make_chats  # noqa: E402
import make_entities  # noqa: E402
import make_orders  # noqa: E402
import make_preferences  # noqa: E402
import make_tickets  # noqa: E402
import make_tool_calls  # noqa: E402

FILES = HERE.parent / "files"


def main() -> None:
    errors = 0
    for doc_id in check_source.targets():
        errors += check_source.check(doc_id, verbose=False)[0]
    if errors:
        sys.exit(f"{errors} errors in qa_source: run check_source.py")
    make_orders.main()
    stats: dict = {"version": "1.0"}
    docs = data.handbook()
    passages = data.passages()
    stats["handbook"] = {
        "documents": len(docs),
        "public": sum(d["audience"] == "public" for d in docs),
        "internal": sum(d["audience"] == "internal" for d in docs),
        "words": sum(d["words"] for d in docs)}
    stats["passages"] = {
        "count": len(passages), "max_words": 160,
        "words": make_tickets._lengths([p["words"] for p in passages])}
    stats["products"] = {"count": len(data.products())}
    orders = json.loads((FILES / "orders.json").read_text(encoding="utf-8"))
    stats["orders"] = {"count": len(orders), "status": {
        s: sum(o["status"] == s for o in orders)
        for s in ("processing", "shipped", "delivered", "returned",
                  "cancelled")}}
    print("tickets ...")
    stats["tickets"] = make_tickets.build()[1]
    print("entities ...")
    stats["entities"] = make_entities.build()[1]
    print("qa, chats, questions ...")
    stats.update(make_chats.build())
    print("preferences ...")
    stats["preferences"] = make_preferences.build()
    print("tool calls ...")
    stats["tool_calls"] = make_tool_calls.build()
    size = sum(p.stat().st_size for p in FILES.rglob("*") if p.is_file()
               and p.name != "STATS.json")
    stats["files_bytes"] = size
    bad = [p.name for p in FILES.rglob("*") if p.is_file()
           and any(b > 127 for b in p.read_bytes())]
    if bad:
        sys.exit(f"non-ASCII bytes in {bad}")
    (FILES / "STATS.json").write_text(json.dumps(stats, indent=1) + "\n",
                                      encoding="utf-8", newline="\n")
    b = stats["tickets"]["baselines"]
    print(f"done: {size / 1e6:.2f} MB in files/; tickets TF-IDF+LR "
          f"{b['tfidf_logreg']['accuracy']}, majority "
          f"{b['majority']['accuracy']}, keywords "
          f"{b['keyword_rule']['accuracy']}")


if __name__ == "__main__":
    main()
