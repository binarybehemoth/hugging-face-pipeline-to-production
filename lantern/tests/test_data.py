"""Counts, splits, ids, shares, leaks and consistency of every data set."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from lantern import data, shop

STOP = set("""a an the and or of to in on for with is are was be it its
i my me we our you your do does did can could should would will what
when where which who how if at by from as that this there their they
have has had not no yes any some so up out about into than then but
much many long get got still just only also""".split())


def content(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+(?:[.'][a-z0-9]+)*",
                                  text.lower()) if w not in STOP}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def split_sizes(rows: list[dict]) -> dict[str, int]:
    return dict(Counter(r["split"] for r in rows))


# ------------------------------------------------------------ handbook

def test_handbook():
    docs = data.handbook()
    assert len(docs) == 60
    assert [d["id"] for d in docs] == [f"hb-{i:03d}" for i in range(1, 61)]
    public = data.handbook("public")
    assert len(public) == 45 and all(d["audience"] == "public"
                                     for d in public)
    assert len(data.handbook("internal")) == 15
    assert all(not d["text"].startswith("---") for d in docs)
    with pytest.raises(ValueError):
        data.handbook("staff")


def test_passages():
    ps = data.passages()
    assert len(ps) == 416
    assert len({p["id"] for p in ps}) == len(ps)
    assert {p["doc_id"] for p in ps} == {d["id"] for d in data.handbook()}
    for p in ps:
        assert p["id"].startswith(p["doc_id"] + "#")
        assert p["text"].split("\n")[0].startswith(p["title"])
        assert p["words"] == len(p["text"].split())
    assert max(p["words"] for p in ps) < 200
    assert data.passages() == ps  # deterministic
    assert len(data.passages(120)) > len(ps) > len(data.passages(250))


def test_products():
    ps = data.products()
    assert len(ps) == 150
    p = ps[0]
    assert isinstance(p["price"], float) and isinstance(p["weight_g"], int)
    assert isinstance(p["clearance"], bool) and isinstance(p["stock"], int)
    assert all(p["rating"] is None or isinstance(p["rating"], float)
               for p in ps)
    assert sum(p["clearance"] for p in ps) == 8


def test_path_and_stats():
    assert data.path("tickets/train.jsonl").is_file()
    assert data.path("handbook").is_dir()
    assert data.path("tickets\\test.jsonl").is_file()
    with pytest.raises(KeyError) as e:
        data.path("nope.csv")
    assert "tickets/train.jsonl" in str(e.value)
    s = data.stats()
    assert s["tickets"]["count"] == 3000
    assert s["files_bytes"] < 8_000_000


# ------------------------------------------------------------- tickets

def test_tickets_counts_and_fields():
    rows = data.tickets()
    assert len(rows) == 3000
    assert split_sizes(rows) == {"train": 2000, "validation": 400,
                                 "test": 600}
    assert len(data.tickets("train")) == 2000
    assert len({r["id"] for r in rows}) == 3000
    assert len({r["text"].lower() for r in rows}) == 3000
    assert set(data.LABELS) == {r["label"] for r in rows}
    assert {r["priority"] for r in rows} == {"low", "normal", "urgent"}
    assert {r["channel"] for r in rows} == {"email", "chat", "form"}
    names = {p["name"] for p in data.products()}
    for r in rows:
        assert r["product"] is None or r["product"] in names
        assert r["order_id"] is None or re.fullmatch(r"LL-\d{5}",
                                                     r["order_id"])
    with pytest.raises(ValueError):
        data.tickets("dev")


def test_ticket_label_shares_and_noise():
    rows = data.tickets()
    want = dict(zip(data.LABELS, (22, 18, 10, 12, 16, 9, 8, 5)))
    clean = Counter(r["label"] for r in rows if not r["noisy"])
    for label, pct in want.items():
        assert abs(clean[label] / 3000 * 100 - pct) < 1.5, label
    noisy = [r for r in rows if r["noisy"]]
    assert len(noisy) == 40 and all(r["split"] == "train" for r in noisy)


def test_ticket_lengths_and_flags():
    rows = data.tickets()
    words = [len(r["text"].split()) for r in rows]
    assert max(words) <= 90
    short = sum(w < 8 for w in words)
    assert 80 <= short <= 100  # the 3% very short messages
    lower = sum(r["text"] == r["text"].lower() for r in rows)
    assert lower >= 360
    for r in rows:
        assert len(re.findall(r"[.!?]+(?=\s|$)", r["text"])) <= 5


def test_ticket_baselines_recorded():
    b = data.stats()["tickets"]["baselines"]
    lr = b["tfidf_logreg"]
    assert 0.82 <= lr["accuracy"] <= 0.90
    assert max(lr["f1"].values()) <= 0.97
    assert b["majority"]["accuracy"] < 0.3
    assert b["keyword_rule"]["accuracy"] < lr["accuracy"]
    assert len(lr["confusion"]["matrix"]) == 8


def test_ticket_real_orders_are_consistent():
    allowed = {"shipping": {"shipped", "delivered"},
               "returns": {"delivered"},
               "refund": {"returned", "cancelled", "delivered"},
               "defect": {"delivered"}, "order_change": {"processing"},
               "account": {"delivered", "shipped"}}
    n = 0
    for r in data.tickets():
        o = shop.ORDERS.get(r["order_id"] or "")
        if o is None or r["noisy"]:
            continue
        n += 1
        assert o["status"] in allowed[r["label"]], r["id"]
        if r["product"]:
            assert r["product"] in {i["name"] for i in o["items"]}, r["id"]
    assert n > 50


# ------------------------------------------------------------ entities

def test_entities_counts():
    rows = data.ticket_entities()
    assert len(rows) == 1500
    assert split_sizes(rows) == {"train": 1000, "validation": 200,
                                 "test": 300}
    assert len({r["id"] for r in rows}) == 1500
    none = sum(not r["spans"] for r in rows)
    assert none == 225  # 15%
    assert len(data.ENTITY_TAGS) == 11 and data.ENTITY_TAGS[0] == "O"
    types = Counter(s["type"] for r in rows for s in r["spans"])
    assert set(types) == set(data.ENTITY_TYPES)


def test_entity_spans_and_tags_agree():
    for r in data.ticket_entities():
        text = r["text"]
        toks = data.tokenize(text)
        assert [t for t, _, _ in toks] == r["tokens"]
        assert len(r["tokens"]) == len(r["ner_tags"])
        assert set(r["ner_tags"]) <= set(data.ENTITY_TAGS)
        tags = ["O"] * len(toks)
        for s in r["spans"]:
            assert text[s["start"]:s["end"]] == s["text"]
            inside = [i for i, (_, a, b) in enumerate(toks)
                      if s["start"] <= a and b <= s["end"]]
            assert inside and toks[inside[0]][1] == s["start"]
            assert toks[inside[-1]][2] == s["end"]
            for k, i in enumerate(inside):
                tags[i] = ("B-" if k == 0 else "I-") + s["type"]
            if s["type"] == "PRODUCT":
                assert 1 <= len(inside) <= 5
        assert tags == r["ner_tags"], r["id"]


def test_entity_test_products_unseen():
    rows = data.ticket_entities()
    train = {s["text"].lower() for r in rows if r["split"] == "train"
             for s in r["spans"] if s["type"] == "PRODUCT"}
    test = [s["text"].lower() for r in rows if r["split"] == "test"
            for s in r["spans"] if s["type"] == "PRODUCT"]
    unseen = sum(t not in train for t in test) / len(test)
    assert unseen >= 0.20
    st = data.stats()["entities"]
    share = (st["test_mentions_of_test_only_products"]
             / st["test_product_mentions"])
    assert abs(share - 0.20) < 0.02


# -------------------------------------------------- questions and qa

def test_questions():
    qs = data.questions()
    assert len(qs) == 80 and len({q["id"] for q in qs}) == 80
    pids = {p["id"]: p for p in data.passages()}
    for q in qs:
        assert all(p in pids for p in q["passage_ids"])
        assert all(pids[p]["doc_id"] in q["doc_ids"]
                   for p in q["passage_ids"])
        if q["type"] == "unanswerable":
            assert q["passage_ids"] == []
        else:
            assert q["passage_ids"]
    q01 = next(q for q in qs if q["id"] == "q01")
    assert q01["passage_ids"] == ["hb-001#2"]


def test_qa_counts_and_coverage():
    rows = data.qa()
    assert len(rows) == 900
    assert split_sizes(rows) == {"train": 700, "validation": 100,
                                 "test": 100}
    assert len({r["id"] for r in rows}) == 900
    pids = {p["id"]: p["doc_id"] for p in data.passages()}
    for r in rows:
        assert pids[r["passage_id"]] == r["doc_id"]
    per_doc = Counter(r["doc_id"] for r in rows)
    assert len(per_doc) == 60
    assert min(per_doc.values()) >= 10 and max(per_doc.values()) <= 20


def test_qa_no_passage_leak():
    rows = data.qa()
    train = {r["passage_id"] for r in rows if r["split"] == "train"}
    val = {r["passage_id"] for r in rows if r["split"] == "validation"}
    test = {r["passage_id"] for r in rows if r["split"] == "test"}
    assert not train & val and not train & test and not val & test
    chat_train = {c["source"] for c in data.chats("train") if c["source"]}
    assert not chat_train & (val | test)


def test_no_overlap_with_gold():
    gold = [content(q["question"]) for q in data.questions()]
    texts = [r["question"] for r in data.qa()]
    texts += [m["content"] for c in data.chats() for m in c["messages"]
              if m["role"] == "user"]
    worst = max(jaccard(content(t), g) for t in texts for g in gold)
    assert worst < 0.5
    golds = {q["question"].lower() for q in data.questions()}
    assert not golds & {t.lower() for t in texts}


# --------------------------------------------------------------- chats

def test_chats_counts_and_kinds():
    rows = data.chats()
    assert len(rows) == 1200
    assert split_sizes(rows) == {"train": 1000, "validation": 100,
                                 "test": 100}
    assert Counter(r["kind"] for r in rows) == {"answer": 900,
                                                "refusal": 150,
                                                "followup": 150}
    two = [r for r in rows
           if sum(m["role"] == "user" for m in r["messages"]) == 2]
    assert len(two) == 150 and all(r["kind"] == "followup" for r in two)
    for r in rows:
        assert r["messages"][0] == {"role": "system",
                                    "content": data.SYSTEM_PROMPT}
        roles = [m["role"] for m in r["messages"][1:]]
        assert roles == ["user", "assistant"] * (len(roles) // 2)
    assert 38 <= len(data.SYSTEM_PROMPT.split()) <= 55


def test_chat_replies_keep_house_style():
    qa_split = {r["passage_id"]: r["split"] for r in data.qa()}
    for c in data.chats():
        for m in c["messages"]:
            if m["role"] == "assistant":
                assert data.check_style(m["content"])["ok"], c["id"]
        last = c["messages"][-1]["content"]
        if c["kind"] == "refusal":
            assert last == data.REFUSAL and c["source"] is None
        else:
            assert data.source_tag(last) == c["source"].split("#")[0]
        if c["kind"] == "answer":
            assert qa_split[c["source"]] == c["split"]


def test_check_style_rules():
    good = "You have 30 days from delivery. Items must be unused.\n[hb-001]"
    assert data.check_style(good) == {"short": True, "no_greeting": True,
                                      "answer_first": True, "amounts": True,
                                      "source_tag": True, "refusal": True,
                                      "ok": True}
    assert data.check_style(data.REFUSAL)["ok"]
    assert not data.check_style("Hi! " + good)["no_greeting"]
    assert not data.check_style(good.replace(".\n", ". Hope this helps!\n"))[
        "no_greeting"]
    assert not data.check_style("Sure, " + good)["answer_first"]
    assert not data.check_style("It costs $5.95.\n[hb-007]")["amounts"]
    assert not data.check_style("It costs USD 5.\n[hb-007]")["amounts"]
    assert data.check_style("It costs USD 5.95.\n[hb-007]")["amounts"]
    assert not data.check_style("You have 30 days. [hb-001]")["source_tag"]
    assert not data.check_style(("word " * 61) + "\n[hb-001]")["short"]
    wrong = "I can't answer that.\n[none]"
    assert not data.check_style(wrong)["refusal"]
    assert data.source_tag(good) == "hb-001"
    assert data.source_tag(data.REFUSAL) == "none"
    assert data.source_tag("no tag here") is None


# ------------------------------------------- preferences, tool calls

def test_preferences():
    rows = data.preferences()
    assert len(rows) == 400 and len({r["id"] for r in rows}) == 400
    assert Counter(r["why"] for r in rows) == {w: 80 for w in (
        "verbose", "no_source", "greeting", "hedging", "wrong_format")}
    train_users = {c["messages"][1]["content"] for c in data.chats("train")}
    for r in rows:
        assert set(r) == {"id", "prompt", "chosen", "rejected", "why"}
        assert data.check_style(r["chosen"])["ok"]
        assert not data.check_style(r["rejected"])["ok"]
        assert r["prompt"][1]["content"] in train_users


def test_tool_calls():
    rows = data.tool_calls()
    assert len(rows) == 240
    assert Counter(r["kind"] for r in rows) == {"none": 60, "one": 140,
                                                "two": 40}
    names = {f.__name__ for f in data.TOOLS}
    assert names == {"get_order", "track_parcel", "product_info",
                     "start_return"}
    for r in rows:
        msgs = r["messages"]
        assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "assistant"
        calls = [m for m in msgs if "tool_calls" in m]
        assert len(calls) == {"none": 0, "one": 1, "two": 2}[r["kind"]]
        for i, m in enumerate(msgs):
            if "tool_calls" in m:
                fn = m["tool_calls"][0]["function"]
                assert m["tool_calls"][0]["type"] == "function"
                assert fn["name"] in names
                result = msgs[i + 1]
                assert result["role"] == "tool"
                assert result["name"] == fn["name"]
                assert json.loads(result["content"]) == shop.call(
                    fn["name"], fn["arguments"])


# --------------------------------------------------------- asset packs

def test_asset_packs_empty_until_added(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "FILES", tmp_path)
    assert data.voice_notes() == [] and data.photos() == []
    (tmp_path / "voice").mkdir()
    (tmp_path / "voice" / "index.jsonl").write_text(
        json.dumps({"id": "V-01", "file": "v01.wav", "text": "hi",
                    "label": "other", "seconds": 1.5}) + "\n",
        encoding="utf-8")
    rows = data.voice_notes()
    assert rows[0]["path"] == tmp_path / "voice" / "v01.wav"
    assert isinstance(rows[0]["path"], Path)
