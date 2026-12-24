"""The data of Larch & Lantern, an outdoor-gear shop in Quarry Falls,
Oregon: every loader returns plain Python (lists of dicts) read from
the files shipped in lantern/files, so every reader has the same data.

    handbook(), passages()     the 60-document handbook, for retrieval
    products()                 the catalog (150 products)
    tickets(split)             3,000 support messages, 8 intents
    ticket_entities(split)     1,500 messages with IOB2 entity tags
    questions()                80 gold retrieval questions (test only)
    qa(split)                  900 question-answer pairs on passages
    chats(split)               1,200 conversations in the house style
    preferences(), tool_calls()   pairs for DPO, tool-call chats
    path(name), stats()        file locations, the statistics
    check_style(text), source_tag(text)   house-style metrics

Nothing here imports torch, transformers, datasets or numpy.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

FILES = Path(__file__).resolve().parent / "files"

LABELS = ("shipping", "returns", "refund", "defect", "product_question",
          "order_change", "account", "other")
"""The 8 ticket intents, in a fixed order (index = class id)."""

LABEL_RULES = {
    "shipping": "where an order is and how it travels: tracking, "
                "delivery times, carriers, delays, lost or stolen "
                "parcels, and items damaged or missing in transit",
    "returns": "sending an item back or exchanging it: the return "
               "window, labels, wrong item, size or color shipped, "
               "exchanges, the status of a return before any refund",
    "refund": "money already in motion: refund status or timing, a "
              "wrong refund amount, a double charge, a charge after a "
              "cancellation, a shipping fee to be refunded",
    "defect": "a faulty or broken product, whatever remedy is asked "
              "(repair, replacement, refund, warranty), including "
              "safety incidents",
    "product_question": "questions about a product before or while "
                        "using it: sizing, specs, compatibility, "
                        "stock, care, recommendations",
    "order_change": "changing or cancelling an order that has not "
                    "shipped: address, size, item, shipping speed",
    "account": "the customer account: login, password, email, saved "
               "address or card, marketing emails, personal data, "
               "the Lantern Club membership and points",
    "other": "everything else: praise, complaints about the site, "
             "partnerships, jobs, stores, gift cards, donations",
}
"""One-line definition of each intent (decide by the main ask)."""

ENTITY_TYPES = ("ORDER", "PRODUCT", "DATE", "MONEY", "CARRIER")
ENTITY_TAGS = ("O",) + tuple(f"{p}-{t}" for t in ENTITY_TYPES
                             for p in ("B", "I"))
"""The 11 IOB2 tags in a fixed order, "O" first (index = class id)."""

TOKEN_PATTERN = r"\w+(?:[-'.@]\w+)*|[^\w\s]"
"""How ticket_entities() splits a text into tokens."""

SYSTEM_PROMPT = (
    "You are Lantern, the support assistant of Larch & Lantern, an "
    "outdoor gear shop. Answer only from the shop's handbook. Be "
    "brief: the answer first, then at most one sentence of "
    "conditions. Write amounts as USD 5.95. End with the source tag "
    "on its own line, like [hb-007].")
"""The one system prompt of every conversation in chats()."""

REFUSAL = ("I can't answer that from the handbook. Please contact "
           "support.\n[none]")
"""The exact reply to a question the handbook does not answer."""

TOOL_SYSTEM_PROMPT = (
    "You are Lantern, the support assistant of Larch & Lantern. The "
    "customer is signed in. Use the tools to look up orders, track "
    "parcels, find products and start returns, and answer briefly from "
    "what they return. Write amounts as USD 5.95. A policy answer ends "
    "with its source tag, like [hb-007].")
"""The system prompt of every conversation in tool_calls()."""

SPLITS = ("train", "validation", "test")


def __getattr__(name: str) -> Any:
    if name == "TOOLS":  # imported late: shop reads orders.json
        from .shop import TOOLS
        return TOOLS
    raise AttributeError(f"module 'lantern.data' has no attribute "
                         f"{name!r}")


# ---------------------------------------------------------------- files

def _names() -> list[str]:
    out = []
    for p in sorted(FILES.rglob("*")):
        rel = p.relative_to(FILES).as_posix()
        if "__pycache__" not in rel:
            out.append(rel)
    return out


def path(name: str) -> Path:
    """The absolute path of a data file or folder in lantern/files.

    path("tickets/train.jsonl"), path("handbook"), path("orders.json")
    Unknown names raise KeyError listing the valid ones.
    """
    name = str(name).replace("\\", "/").strip("/")
    names = _names()
    if name in names:
        return FILES / name
    shown = [n for n in names if not n.startswith("handbook/")]
    raise KeyError(f"{name!r} is not a lantern data file; valid names: "
                   + ", ".join(shown) + ", handbook/<file>.md")


def _jsonl(rel: str) -> list[dict[str, Any]]:
    with open(FILES / rel, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _split_set(folder: str, split: str | None) -> list[dict[str, Any]]:
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS} or None, "
                         f"not {split!r}")
    if split is not None:
        return _jsonl(f"{folder}/{split}.jsonl")
    rows = []
    for s in SPLITS:
        for row in _jsonl(f"{folder}/{s}.jsonl"):
            row["split"] = s
            rows.append(row)
    return sorted(rows, key=lambda r: r["id"])


def stats() -> dict[str, Any]:
    """The statistics written by the build (files/STATS.json)."""
    with open(FILES / "STATS.json", encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------- handbook

def _front(raw: str) -> tuple[dict[str, str], str]:
    meta: dict[str, str] = {}
    body = raw
    if raw.startswith("---\n"):
        head, _, body = raw[4:].partition("\n---\n")
        for line in head.splitlines():
            key, sep, value = line.partition(":")
            if sep:
                meta[key.strip()] = value.strip()
    return meta, body.strip("\n") + "\n"


def handbook(audience: str | None = None) -> list[dict[str, Any]]:
    """The 60 handbook documents, sorted by id.

    Fields: id, title, category, audience ("public" or "internal"),
    updated, text (the Markdown body without front matter), words.
    audience="public" or "internal" keeps only those documents.
    Example row: {"id": "hb-007", "title": "Shipping Options and
    Rates", "category": "shipping", "audience": "public", "updated":
    "2026-...", "text": "# Shipping Options and Rates\\n...", "words":
    677}
    """
    if audience not in (None, "public", "internal"):
        raise ValueError("audience must be None, 'public' or 'internal'")
    docs = []
    for p in sorted((FILES / "handbook").glob("hb-*.md")):
        meta, body = _front(p.read_text(encoding="utf-8"))
        if audience and meta.get("audience") != audience:
            continue
        docs.append({"id": meta["id"], "title": meta["title"],
                     "category": meta.get("category", ""),
                     "audience": meta.get("audience", ""),
                     "updated": meta.get("updated", ""),
                     "text": body, "words": len(body.split())})
    return docs


def _blocks(lines: list[str]) -> list[str]:
    """Paragraphs (blank-line separated); a heading joins the next."""
    blocks: list[list[str]] = [[]]
    for line in lines:
        if not line.strip():
            blocks.append([])
        elif line.startswith("#"):
            blocks.append([line])
        else:
            blocks[-1].append(line)
    out: list[str] = []
    carry = ""
    for b in blocks:
        if not b:
            continue
        text = "\n".join(b)
        if len(b) == 1 and b[0].startswith("#"):
            carry = carry + text + "\n" if carry else text + "\n"
            continue
        out.append(carry + text)
        carry = ""
    if carry:
        out.append(carry.rstrip("\n"))
    return out


_ITEM = re.compile(r"^(?:[-*] |\d+\. )")


def _pieces(blocks: list[str], max_words: int) -> list[tuple[str, str]]:
    """(text, header) pieces: a block longer than max_words that is a
    table or a list is cut into its rows or items. header is "" for a
    whole block, the table's two header lines for a table row, and
    "-" for a list item that continues its list."""
    out: list[tuple[str, str]] = []
    for block in blocks:
        lines = block.split("\n")
        lead = [ln for ln in lines if ln.startswith("#")]
        rest = lines[len(lead):]
        if len(block.split()) <= max_words or not rest:
            out.append((block, ""))
            continue
        if all(ln.startswith("|") for ln in rest) and len(rest) > 3:
            header = "\n".join(rest[:2])
            out.append(("\n".join(lead + rest[:3]), ""))
            out.extend((ln, header) for ln in rest[3:])
        elif _ITEM.match(rest[0]):
            items: list[list[str]] = []
            for ln in rest:
                if _ITEM.match(ln) or not items:
                    items.append([ln])
                else:
                    items[-1].append(ln)
            out.append(("\n".join(lead + items[0]), ""))
            out.extend(("\n".join(it), "-") for it in items[1:])
        else:
            out.append((block, ""))
    return out


def _chunks(pieces: list[tuple[str, str]], max_words: int) -> list[str]:
    """Pieces packed into chunk texts of at most max_words (balanced)."""
    sizes = [len(t.split()) for t, _ in pieces]
    total = sum(sizes)
    n = max(1, -(-total // max_words))
    target = total / n
    groups: list[list[tuple[str, str]]] = [[]]
    words = 0
    for piece, size in zip(pieces, sizes):
        if groups[-1] and (words + size > max_words or
                           (words >= target * 0.85 and
                            abs(words + size - target) > abs(words - target))):
            groups.append([])
            words = 0
        groups[-1].append(piece)
        words += size
    texts = []
    for group in groups:
        parts: list[str] = []
        for i, (text, header) in enumerate(group):
            if header and header != "-" and i == 0:
                text = header + "\n" + text  # a table goes on
            if parts and header:
                parts[-1] += "\n" + text
            else:
                parts.append(text)
        texts.append("\n\n".join(parts))
    return texts


def passages(max_words: int = 160) -> list[dict[str, Any]]:
    """The retrieval corpus: every document split at its ## headings,
    and sections longer than max_words split at paragraph ends.

    Fields: id ("hb-007#2"), doc_id, title (of the document), heading
    (of the section; the title for the text before the first ##),
    text (first line "Title: Heading", then the section text; tables
    kept as Markdown lines; an oversized list or table is cut between
    items, a table repeating its header), words. With the default 160
    there are 416 passages (the tests fix the number).
    Example row: {"id": "hb-007#3", "doc_id": "hb-007", "title":
    "Shipping Options and Rates", "heading": "Free Standard
    Shipping", "text": "Shipping Options and Rates: Free Standard
    Shipping\\nStandard shipping is free when ...", "words": 163}
    """
    out = []
    for doc in handbook():
        sections: list[tuple[str, list[str]]] = [(doc["title"], [])]
        for line in doc["text"].splitlines():
            if line.startswith("# ") and not sections[0][1] \
                    and len(sections) == 1:
                continue  # the document title itself
            if line.startswith("## "):
                sections.append((line[3:].strip(), []))
            else:
                sections[-1][1].append(line)
        n = 0
        for heading, lines in sections:
            blocks = _blocks(lines)
            if not blocks:
                continue
            for chunk in _chunks(_pieces(blocks, max_words), max_words):
                n += 1
                first = (doc["title"] if heading == doc["title"]
                         else f"{doc['title']}: {heading}")
                text = first + "\n" + chunk
                out.append({"id": f"{doc['id']}#{n}",
                            "doc_id": doc["id"], "title": doc["title"],
                            "heading": heading, "text": text,
                            "words": len(text.split())})
    return out


# ------------------------------------------------------------- products

def products() -> list[dict[str, Any]]:
    """The 150 catalog rows of products.csv, sorted by sku.

    Fields: sku, name, category, brand, price (float, USD), weight_g
    (int), rating (float or None), clearance (bool; the "2025
    Edition" items are final sale), warranty (str), stock (int),
    description.
    Example row: {"sku": "ACC-9001", "name": "Emberline Isobutane
    Fuel 230 g", "category": "accessories", "brand": "Emberline",
    "price": 6.5, "weight_g": 370, "rating": 4.6, "clearance": False,
    "warranty": "none", "stock": 132, "description": "230 g ..."}
    """
    with open(FILES / "products.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        out.append({"sku": r["sku"], "name": r["name"],
                    "category": r["category"], "brand": r["brand"],
                    "price": float(r["price"]),
                    "weight_g": int(r["weight_g"]),
                    "rating": float(r["rating"]) if r["rating"] else None,
                    "clearance": r["clearance"] == "1",
                    "warranty": r["warranty"], "stock": int(r["stock"]),
                    "description": r["description"]})
    return sorted(out, key=lambda r: r["sku"])


# ------------------------------------------------------------- tickets

def tickets(split: str | None = None) -> list[dict[str, Any]]:
    """3,000 customer messages to the support desk (classification).

    Splits: "train" 2,000, "validation" 400, "test" 600 (fixed); None
    returns all 3,000 with a "split" field. Fields: id ("T-00001"),
    text, label (one of LABELS), priority ("low", "normal",
    "urgent"), order_id (str or None), product (a catalog name or
    None), channel ("email", "chat", "form"), noisy (bool: True for
    the 2% of train rows whose label is wrong on purpose).
    The label is the customer's MAIN ask:
      shipping          where the order is, tracking, delays, lost
                        parcels, damage or loss in transit
      returns           send back or exchange; wrong item/size/color
      refund            money already in motion (status, amount,
                        double charge, charge after cancelling)
      defect            a faulty or broken product, whatever remedy
      product_question  sizing, specs, stock, care, advice
      order_change      change or cancel an order not yet shipped
      account           login, email, data, marketing, Lantern Club
      other             everything else
    priority follows hb-050: "urgent" for safety incidents, account
    takeovers, a deadline within days or a third message; "low" for
    questions and feedback; "normal" otherwise.
    Example row: {"id": "T-00592", "text": "Can I still edit my order
    LL-48512? I need a different size of the Merino Base Layer Top.",
    "label": "order_change", "priority": "normal", "order_id":
    "LL-48512", "product": "Larch Line Merino Base Layer Top",
    "channel": "chat", "noisy": False}
    """
    return _split_set("tickets", split)


def ticket_entities(split: str | None = None) -> list[dict[str, Any]]:
    """1,500 messages with entities (token classification).

    Splits 1,000 / 200 / 300. Fields: id ("E-0001"), text, tokens
    (split by TOKEN_PATTERN), ner_tags (IOB2 strings from
    ENTITY_TAGS), spans (list of {"start", "end", "type", "text"},
    character offsets into text). Types: ORDER (LL-48213), PRODUCT
    (catalog names and short forms, 1 to 5 tokens), DATE (a specific
    day: "March 2", "12/03", "last Tuesday"; "today" or "last week"
    stay O), MONEY ("USD 129.00", "129 dollars"), CARRIER. 15% of the
    messages have no entity; 20% of the product mentions in test name
    products that never occur in train.
    Example row: {"id": "E-0470", "text": "Can you replace the
    Sablecrest Gaiters on order LL-44943 with the women's version?",
    "tokens": ["Can", "you", "replace", "the", "Sablecrest",
    "Gaiters", "on", "order", "LL-44943", ...], "ner_tags": ["O", "O",
    "O", "O", "B-PRODUCT", "I-PRODUCT", "O", "O", "B-ORDER", ...],
    "spans": [{"start": 20, "end": 38, "type": "PRODUCT", "text":
    "Sablecrest Gaiters"}, {"start": 48, "end": 56, "type": "ORDER",
    "text": "LL-44943"}]}
    """
    return _split_set("entities", split)


def tokenize(text: str) -> list[tuple[str, int, int]]:
    """(token, start, end) for every token of text (TOKEN_PATTERN)."""
    return [(m.group(), m.start(), m.end())
            for m in re.finditer(TOKEN_PATTERN, text)]


# ------------------------------------------------------- questions, qa

def questions() -> list[dict[str, Any]]:
    """The 80 gold retrieval questions: the TEST set of every
    retrieval measurement (derive no training data from them).

    Fields: id ("q01"), question, answer, doc_ids, type, facts (the
    strings the answer must contain), passage_ids (the passages of
    passages() that hold the facts).
    8 are "unanswerable" (no doc_ids, no passage_ids).
    Example row: {"id": "q01", "question": "My tent got delivered on
    March 2. How long do I have to change my mind and send it back?",
    "answer": "You have 30 days from delivery, so until April 1, ...",
    "doc_ids": ["hb-001"], "type": "numeric", "facts": ["30 days"],
    "passage_ids": ["hb-001#2"]}
    """
    return _jsonl("questions.jsonl")


def qa(split: str | None = None) -> list[dict[str, Any]]:
    """900 question-answer pairs, each answerable from one passage.

    Splits 700 / 100 / 100, made BY PASSAGE: no passage of validation
    or test occurs in train. Fields: id ("Q-0001"), question, answer
    (1 or 2 sentences), passage_id, doc_id.
    Written by hand from the passages; none paraphrases a question of
    questions().
    Example row: {"id": "Q-0640", "question": "What should a valid
    order id look like?", "answer": "An order id is LL- followed by
    five digits, for example LL-10000.", "passage_id": "hb-043#3",
    "doc_id": "hb-043"}
    """
    return _split_set("qa", split)


def chats(split: str | None = None) -> list[dict[str, Any]]:
    """1,200 conversations in the messages format, house style.

    Splits 1,000 / 100 / 100 (an answer's split is its passage's;
    refusals and follow-ups are all in train). Fields: id ("C-0001"),
    messages (list of {"role", "content"}: system, user, assistant,
    and for follow-ups a second user and assistant turn), source
    (passage id or None), kind ("answer" 900, "refusal" 150,
    "followup" 150). Every assistant reply passes check_style().
    Example row: {"id": "C-0048", "messages": [{"role": "system",
    "content": SYSTEM_PROMPT}, {"role": "user", "content": "I deleted
    the email with my return label in it. What should I do?"},
    {"role": "assistant", "content": "Reply to any email from us with
    your return id and we will resend the label.\\n[hb-003]"}],
    "source": "hb-003#5", "kind": "answer"}
    """
    return _split_set("chats", split)


def preferences() -> list[dict[str, Any]]:
    """400 preference pairs for DPO, made by rule from train chats.

    Fields: id ("P-0001"), prompt (messages: system and user), chosen
    (the house-style reply), rejected (the same content made worse),
    why ("verbose", "no_source", "greeting", "hedging",
    "wrong_format"; 80 of each). Every rejected reply fails
    check_style(); every chosen one passes.
    Example row: {"id": "P-0001", "prompt": [{"role": "system", ...},
    {"role": "user", "content": "I placed my order on May 1 but
    tracking says it was delivered May 6. ..."}], "chosen": "Your 30
    days count from the May 6 delivery date ...\\n[hb-001]",
    "rejected": "...", "why": "..."}
    """
    return _jsonl("preferences.jsonl")


def tool_calls() -> list[dict[str, Any]]:
    """240 tool-calling conversations (Transformers chat format).

    Fields: id ("TC-001"), messages, tools_used (list of names),
    kind ("none" 60, "one" 140, "two" 40). An assistant turn that
    calls a tool carries "tool_calls": [{"type": "function",
    "function": {"name": ..., "arguments": {...}}}] and is followed
    by {"role": "tool", "name": ..., "content": "<json>"} with what
    lantern.shop really returns. The system prompt is
    TOOL_SYSTEM_PROMPT. Use tools=lantern.data.TOOLS.
    Example row: {"id": "TC-001", "messages": [{"role": "system",
    ...}, {"role": "user", "content": "When will LL-48213 arrive?"},
    {"role": "assistant", "tool_calls": [{"type": "function",
    "function": {"name": "track_parcel", "arguments": {"order_id":
    "LL-48213"}}}]}, {"role": "tool", "name": "track_parcel",
    "content": "{\\"order_id\\": \\"LL-48213\\", ...}"}, {"role":
    "assistant", "content": "Your parcel is with Pinecrest Parcel
    ..."}], "tools_used": ["track_parcel"], "kind": "one"}
    """
    return _jsonl("tool_calls.jsonl")


# ---------------------------------------------------------- asset packs

def _assets(folder: str) -> list[dict[str, Any]]:
    index = FILES / folder / "index.jsonl"
    if not index.is_file():
        return []
    rows = _jsonl(f"{folder}/index.jsonl")
    for row in rows:
        row["path"] = FILES / folder / row["file"]
    return sorted(rows, key=lambda r: r["id"])


def voice_notes() -> list[dict[str, Any]]:
    """Recorded voice notes of customers (WAV files), for the audio
    chapters; an empty list until the pack is added to files/voice.

    Fields: id, file, text (what is said), label (an intent of
    LABELS), seconds, path (absolute pathlib.Path of the WAV file).
    """
    return _assets("voice")


def photos() -> list[dict[str, Any]]:
    """Product photos (PNG files), for the vision chapters; an empty
    list until the pack is added to files/photos.

    Fields: id, file, product (a catalog name), category, caption,
    path (absolute pathlib.Path of the PNG file).
    """
    return _assets("photos")


# --------------------------------------------------------- house style

_TAG_LINE = re.compile(r"^\[(hb-\d{3}|none)\]$")
_TAG_ANY = re.compile(r"\[(?:hb-\d{3}|none)\]")
_GREETING = re.compile(
    r"^\W*(hi|hello|hey|dear|greetings|good (morning|afternoon|evening)"
    r"|thanks for|thank you for|great question|good question)\b", re.I)
_CLOSING = re.compile(
    r"(hope (this|that) helps|let me know|feel free|happy to help|glad "
    r"to help|have a (great|nice|good|lovely)|best regards|kind regards"
    r"|cheers|anything else|(don't|do not) hesitate|thanks for "
    r"(asking|reaching|contacting|your)|thank you for (asking|reaching"
    r"|contacting|your))", re.I)
_OPENER = re.compile(
    r"^\W*(sure|certainly|of course|absolutely|okay|ok|well|so,|i think"
    r"|i believe|i'm not sure|i am not sure|it seems|probably|maybe"
    r"|perhaps|as an ai|i'd be happy|i would be happy|i'm happy|let me"
    r"|based on|according to)\b", re.I)
_SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")
_AMOUNT_BAD = re.compile(
    r"\$|\bdollars?\b|\bbucks\b|\bcents?\b|\d\s*USD\b|USD(?! \d)|\bEUR\b"
    r"|\bGBP\b", re.I)
_USD = re.compile(r"USD (\d[\d,]*(?:\.\d+)?)")
_USD_OK = re.compile(r"^\d{1,3}(?:,\d{3})*\.\d{2}$")


def source_tag(text: str) -> str | None:
    """The source tag on the last line: "hb-007", "none" or None."""
    lines = [ln.strip() for ln in str(text).strip().splitlines()]
    if not lines:
        return None
    m = _TAG_LINE.match(lines[-1])
    return m.group(1) if m else None


def check_style(text: str) -> dict[str, bool]:
    """The six house-style rules of an assistant reply, checked.

    Keys (True = rule kept):
      short        1. at most 60 words before the tag line
      no_greeting  2. no greeting at the start, no closing phrase
      answer_first 3. the answer first (no "Sure,", "I think", ...
                      opener) and at most 3 sentences: the answer
                      (1 or 2) and at most one sentence of conditions
      amounts      4. amounts written "USD 5.95": no $, no
                      "dollars", two decimals after every USD
      source_tag   5. the last line is the tag alone: [hb-007] or
                      [none], and no tag anywhere else
      refusal      6. a [none] reply is exactly REFUSAL (and the
                      refusal sentence never carries another tag)
      ok           all six
    """
    text = str(text).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    tag = source_tag(text)
    body = " ".join(lines[:-1] if tag else lines)
    words = len(body.split())
    sentences = len(_SENTENCE_END.findall(body)) or (1 if body else 0)
    amounts_ok = not _AMOUNT_BAD.search(body) and all(
        _USD_OK.match(a) for a in _USD.findall(body))
    refusal_sentence = REFUSAL.splitlines()[0]
    out = {
        "short": 0 < words <= 60,
        "no_greeting": not _GREETING.search(body)
        and not _CLOSING.search(body),
        "answer_first": not _OPENER.search(body) and 1 <= sentences <= 3,
        "amounts": amounts_ok,
        "source_tag": tag is not None and len(lines) >= 2
        and len(_TAG_ANY.findall(text)) == 1,
        "refusal": (text == REFUSAL) if tag == "none"
        else refusal_sentence not in body,
    }
    out["ok"] = all(out.values())
    return out
