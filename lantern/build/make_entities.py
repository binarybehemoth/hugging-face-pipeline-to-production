"""Make files/entities/{train,validation,test}.jsonl: 1,500 support
messages with entity spans and IOB2 tags, for token classification.

    python make_entities.py

The messages come from the same grammar as the tickets (make_tickets.py),
with extra detail sentences so that most carry several entities. Every
entity is written by a slot, so its character span is known exactly:
ORDER (LL-48213), PRODUCT (a catalog name or a short form of 1 to 5
tokens), DATE (a specific day: "March 2", "12/03", "last Tuesday"; words
like today or last week stay O), MONEY ("USD 129.00", "129 dollars"),
CARRIER (Pinecrest Parcel, Bluejay Express, Northstar Global Post and
their first words). 15% of the messages have no entity. A fifth of the
eligible products are kept for the test split only, and exactly 20% of
the test product mentions use them, so a model can be measured on names
it never saw.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

from lantern import data  # noqa: E402
import make_tickets as mt  # noqa: E402

OUT = HERE.parent / "files" / "entities"
SEED = 4821
SIZES = {"train": 1000, "validation": 200, "test": 300}
NO_ENTITY = 0.15
TEST_ONLY_SHARE = 0.20  # of the eligible products, and of test mentions
P_DETAIL = (0.15, 0.45, 0.40)  # 0, 1 or 2 detail sentences


def eligible(products: list[dict]) -> list[dict]:
    """Products with a written form of at most 5 tokens."""
    out = []
    for p in products:
        if any(x in p["name"] for x in mt.SIDELINE):
            continue
        if any(len(data.tokenize(f)) <= 5 for f in mt.product_forms(p)):
            out.append(p)
    return out


def test_only(products: list[dict], rng: random.Random) -> set[str]:
    """A fifth of the products of every category, for test only."""
    names: set[str] = set()
    by_cat: dict[str, list[dict]] = {}
    for p in products:
        by_cat.setdefault(p["category"], []).append(p)
    for cat in sorted(by_cat):
        group = sorted(by_cat[cat], key=lambda p: p["sku"])
        k = max(1, round(len(group) * TEST_ONLY_SHARE))
        names |= {p["name"] for p in rng.sample(group, k)}
    return names


def tags_for(text: str, spans: list[tuple[int, int, str]]
             ) -> tuple[list[str], list[str]] | None:
    """Tokens and IOB2 tags, or None when a span cuts a token."""
    toks = data.tokenize(text)
    starts = {s for _, s, _ in toks}
    ends = {e for _, _, e in toks}
    for a, b, _ in spans:
        if a not in starts or b not in ends:
            return None
    tags = []
    for _, s, e in toks:
        tag = "O"
        for a, b, t in spans:
            if a <= s and e <= b:
                tag = ("B-" if s == a else "I-") + t
        tags.append(tag)
    return [t for t, _, _ in toks], tags


def message(gen: mt.Generator, rng: random.Random, want_entities: bool
            ) -> tuple[str, list] | None:
    """One message, with or without entities."""
    intent = rng.choices(list(mt.COUNTS), weights=list(mt.COUNTS.values()))[0]
    channel = rng.choices(["email", "chat", "form"], weights=[45, 30, 25])[0]
    flags = set()
    if rng.random() < 0.08:
        flags.add("typo")
    def extra(intent: str, ask: str) -> tuple[str, ...]:
        if not want_entities:
            return ()
        k = rng.choices([0, 1, 2], weights=P_DETAIL)[0]
        unshipped = intent == "order_change" or "cancel" in ask.lower()
        pool = [t for t, f in gen.g["detail"] if not (unshipped and f == "*")]
        return tuple(rng.sample(pool, k))

    text, spans, _ = mt.compose(gen, intent, channel, flags, set(), "train",
                                extra)
    if bool(spans) != want_entities:
        return None
    if "typo" in flags:
        text, spans = mt.add_typos(rng, text, spans, 1)
    if rng.random() < 0.12:
        text = text.lower()
    if not 3 <= len(text.split()) <= 110:
        return None
    return text, spans


def build() -> tuple[list[dict], dict[str, Any]]:
    rng = random.Random(SEED)
    grammar = mt.load_grammar()
    orders = json.loads((HERE.parent / "files" / "orders.json")
                        .read_text(encoding="utf-8"))
    products = eligible(data.products())
    held = test_only(products, rng)
    seen_texts: set[str] = set()
    rows: list[dict] = []
    for split, n in SIZES.items():
        n_none = round(n * NO_ENTITY)
        kinds = [False] * n_none + [True] * (n - n_none)
        rng.shuffle(kinds)
        common = mt.Generator(rng, grammar, products, orders, max_tokens=5,
                              exclude=held)
        special = mt.Generator(rng, grammar, products, orders, max_tokens=5,
                               only=held)
        mentions = held_mentions = 0
        for want in kinds:
            for _ in range(500):
                use_held = (split == "test" and want and held_mentions <
                            TEST_ONLY_SHARE * (mentions + 1))
                gen = special if use_held else common
                out = message(gen, rng, want)
                if out is None:
                    continue
                text, spans = out
                n_prod = sum(t == "PRODUCT" for _, _, t in spans)
                if split == "test" and want and use_held and n_prod == 0:
                    continue  # a held name must actually be mentioned
                tagged = tags_for(text, spans)
                key = " ".join(text.lower().split())
                if tagged is None or key in seen_texts:
                    continue
                break
            else:
                raise RuntimeError("cannot make an entity message")
            seen_texts.add(key)
            if split == "test":
                mentions += n_prod
                held_mentions += n_prod if use_held else 0
            tokens, tags = tagged
            rows.append({"split": split, "text": text, "tokens": tokens,
                         "ner_tags": tags,
                         "spans": [{"start": a, "end": b, "type": t,
                                    "text": text[a:b]}
                                   for a, b, t in sorted(spans)]})
    for i, r in enumerate(rows, 1):
        r["id"] = f"E-{i:04d}"
    OUT.mkdir(parents=True, exist_ok=True)
    for split in SIZES:
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8",
                  newline="\n") as f:
            for r in rows:
                if r["split"] == split:
                    rec = {k: r[k] for k in ("id", "text", "tokens",
                                             "ner_tags", "spans")}
                    f.write(json.dumps(rec, ensure_ascii=True) + "\n")
    return rows, stats(rows, held)


def stats(rows: list[dict], held: set[str]) -> dict[str, Any]:
    def low(s: dict) -> str:
        return s["text"].lower()
    train_prod = {low(s) for r in rows if r["split"] == "train"
                  for s in r["spans"] if s["type"] == "PRODUCT"}
    test_prod = [s for r in rows if r["split"] == "test"
                 for s in r["spans"] if s["type"] == "PRODUCT"]
    unseen = sum(low(s) not in train_prod for s in test_prod)
    held_low = set()
    for p in data.products():
        if p["name"] in held:
            held_low |= {f.lower() for f in mt.product_forms(p)}
    from_held = sum(low(s) in held_low for s in test_prod)
    out: dict[str, Any] = {
        "count": len(rows),
        "splits": dict(Counter(r["split"] for r in rows)),
        "no_entity": sum(not r["spans"] for r in rows),
        "entities": dict(Counter(s["type"] for r in rows for s in r["spans"])),
        "entities_by_split": {sp: dict(Counter(
            s["type"] for r in rows if r["split"] == sp for s in r["spans"]))
            for sp in SIZES},
        "tags": dict(Counter(t for r in rows for t in r["ner_tags"])),
        "tokens": mt._lengths([len(r["tokens"]) for r in rows]),
        "test_only_products": len(held),
        "test_product_mentions": len(test_prod),
        "test_mentions_of_test_only_products": from_held,
        "test_product_mentions_unseen_in_train": unseen,
    }
    return out


if __name__ == "__main__":
    _, s = build()
    print(json.dumps(s, indent=1))
