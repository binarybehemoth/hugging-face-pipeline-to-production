"""Make files/preferences.jsonl: 400 preference pairs for DPO.

    python make_preferences.py      (after make_chats.py)

Each pair takes a TRAIN conversation of kind "answer": the prompt is its
system and user messages, "chosen" is its house-style reply, and
"rejected" is the same content made worse by one named rule (80 each):

    verbose       a preamble and two padding sentences (over 60 words)
    no_source     the source tag line dropped
    greeting      a greeting before and a closing phrase after
    hedging       an unsure opener and a doubting last sentence
    wrong_format  a bullet, amounts as "6.95 dollars", the source in
                  parentheses instead of the tag line

Every rejected reply fails lantern.data.check_style; every chosen passes.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from lantern import data  # noqa: E402

OUT = HERE.parent / "files" / "preferences.jsonl"
SEED = 400
WHYS = ("verbose", "no_source", "greeting", "hedging", "wrong_format")
PER_WHY = 80
PREAMBLES = ("That is a good question, and I am glad you asked about it.",
             "Let me explain this carefully so that everything is clear.",
             "Here is everything you need to know about this topic.",
             "Thank you for your question, which comes up quite often.")
PADDING = ("This is part of the standard policy that the shop applies to "
           "every customer and every order, so the same rule holds in your "
           "case as well.",
           "It is always a good idea to keep your order confirmation and any "
           "emails from us, because they make it much easier to sort things "
           "out later on.",
           "If anything about your situation is different from the usual "
           "case, the support team will be glad to look at the details with "
           "you.",
           "Rules like this one exist so that everyone is treated the same "
           "way and knows what to expect from the very start.",
           "Many customers ask about this, so you are certainly not the only "
           "one who has wondered about it.")
GREETINGS = ("Hi there! Thanks for reaching out.", "Hello! Great question.",
             "Hi! Thanks for contacting Larch & Lantern.",
             "Hey there, thanks for your message.")
CLOSINGS = ("Hope this helps, and have a great day!",
            "Let me know if there is anything else I can do.",
            "Happy trails, and feel free to ask more questions!",
            "Thanks again for shopping with us!")
HEDGES = ("I think ", "I believe ", "I'm not sure, but ", "It seems that ",
          "Probably ")
DOUBTS = ("But please double-check, as I may be wrong about this.",
          "I could be mistaken, so you may want to confirm it.",
          "Don't hold me to that, though.")


def split_reply(reply: str) -> tuple[str, str]:
    lines = [ln.strip() for ln in reply.strip().splitlines() if ln.strip()]
    return " ".join(lines[:-1]), lines[-1]


def worsen(reply: str, why: str, rng: random.Random) -> str:
    body, tag = split_reply(reply)
    if why == "verbose":
        pads = rng.sample(PADDING, 2)
        return f"{rng.choice(PREAMBLES)} {body} {pads[0]} {pads[1]}\n{tag}"
    if why == "no_source":
        return body
    if why == "greeting":
        return f"{rng.choice(GREETINGS)} {body} {rng.choice(CLOSINGS)}\n{tag}"
    if why == "hedging":
        first, rest = body[:1], body[1:]
        if not re.match(r"(I\b|[A-Z]{2}|[A-Z][a-z]+ [A-Z0-9])", body):
            first = first.lower()
        return f"{rng.choice(HEDGES)}{first}{rest} {rng.choice(DOUBTS)}\n{tag}"
    if why == "wrong_format":
        text = re.sub(r"USD (\d[\d,]*\.\d\d)", r"\1 dollars", body)
        return f"- {text} (Source: {tag.strip('[]')})"
    raise ValueError(why)


def build() -> dict[str, Any]:
    rng = random.Random(SEED)
    train = [c for c in data.chats("train") if c["kind"] == "answer"]
    picked = sorted(rng.sample(train, PER_WHY * len(WHYS)),
                    key=lambda c: c["id"])
    whys = [w for w in WHYS for _ in range(PER_WHY)]
    rng.shuffle(whys)
    rows = []
    for i, (chat, why) in enumerate(zip(picked, whys), 1):
        chosen = chat["messages"][-1]["content"]
        rejected = worsen(chosen, why, rng)
        assert data.check_style(chosen)["ok"], chat["id"]
        assert not data.check_style(rejected)["ok"], (chat["id"], why)
        rows.append({"id": f"P-{i:04d}", "prompt": chat["messages"][:2],
                     "chosen": chosen, "rejected": rejected, "why": why})
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
    failed = Counter()
    for r in rows:
        for k, v in data.check_style(r["rejected"]).items():
            if not v and k != "ok":
                failed[f"{r['why']}:{k}"] += 1
    return {"count": len(rows), "why": dict(Counter(r["why"] for r in rows)),
            "rejected_failing_rules": dict(sorted(failed.items()))}


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
