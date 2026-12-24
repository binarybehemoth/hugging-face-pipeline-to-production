"""Make files/qa/*.jsonl, files/chats/*.jsonl and files/questions.jsonl
from the hand-written sources:

    qa_source/hb-NNN.jsonl   question-answer pairs, each with its
                             house-style reply, and two-turn follow-ups
                             (written by hand, document by document;
                             check_source.py checks them)
    chat_source/refusals.txt 150 questions the handbook does not answer
    gold_questions.json      the 80 gold retrieval questions

    python make_chats.py

The pairs are split 700 / 100 / 100 BY PASSAGE: the passages of the
validation and test pairs never occur in train (and no follow-up uses
them). Every pair becomes an "answer" conversation in its passage's
split; the follow-ups and refusals are all in train.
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

FILES = HERE.parent / "files"
SOURCE = HERE / "qa_source"
REFUSALS = HERE / "chat_source" / "refusals.txt"
GOLD = HERE / "gold_questions.json"
SEED = 900
EVAL_SIZE = 100  # pairs in validation and in test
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


def read_sources() -> tuple[list[dict], list[dict]]:
    """All qa records and follow-ups, in document and file order."""
    qa, follow = [], []
    for path in sorted(SOURCE.glob("hb-*.jsonl")):
        doc_id = path.stem
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rec["doc_id"] = doc_id
            (qa if rec["kind"] == "qa" else follow).append(rec)
    return qa, follow


def split_by_passage(qa: list[dict], blocked: set[str]) -> dict[str, str]:
    """{passage id: split} for the passages of validation and test."""
    counts = Counter(r["passage_id"] for r in qa)
    cands = sorted(p for p in counts if p not in blocked)
    for attempt in range(1000):
        rng = random.Random(SEED + attempt)
        order = cands[:]
        rng.shuffle(order)
        picked: dict[str, str] = {}
        for split in ("test", "validation"):
            total = 0
            for p in order:
                if p not in picked and total + counts[p] <= EVAL_SIZE:
                    picked[p] = split
                    total += counts[p]
                if total == EVAL_SIZE:
                    break
            if total != EVAL_SIZE:
                break
        else:
            return picked
    raise RuntimeError("no passage split gives 100 / 100 pairs")


GOLD_FIX = {  # checked by eye: where a fact such as "30 days" recurs, the
    "q01": ["hb-001#2"],              # match picked the wrong section
    "q07": ["hb-007#2", "hb-007#3"],  # both state the USD 75.00 line
    "q11": ["hb-003#3", "hb-003#4"],  # the steps, not the tips
    "q21": ["hb-014#2"],              # the table of warranty periods
}


def gold_questions() -> list[dict[str, Any]]:
    """The 80 gold questions with the passages that hold their facts:
    a greedy cover of the facts by passages of the gold documents, then
    GOLD_FIX (checked by eye)."""
    passages = data.passages()
    out = []
    for q in json.loads(GOLD.read_text(encoding="utf-8")):
        cands = [p for p in passages if p["doc_id"] in q["doc_ids"]]
        norm = lambda s: " ".join(s.lower().split())
        left = [f for f in q["facts"]]
        chosen: list[str] = []
        qwords = content(q["question"] + " " + q["answer"])
        while left:
            best, best_key = None, (0, 0.0)
            for p in cands:
                n = sum(norm(f) in norm(p["text"]) for f in left)
                key = (n, jaccard(qwords, content(p["text"])))
                if n and key > best_key:
                    best, best_key = p, key
            if best is None:
                break
            chosen.append(best["id"])
            left = [f for f in left if norm(f) not in norm(best["text"])]
        rec = {k: q[k] for k in ("id", "question", "answer", "doc_ids",
                                 "type", "facts")}
        chosen = GOLD_FIX.get(q["id"], chosen)
        rec["passage_ids"] = sorted(chosen, key=lambda i: (
            i.split("#")[0], int(i.split("#")[1])))
        out.append(rec)
    return out


def refusal_prompts() -> list[tuple[str, str]]:
    """(section, question) of the 150 refusals."""
    out, section = [], ""
    for line in REFUSALS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        out.append((section, line))
    return out


def build() -> dict[str, Any]:
    qa_src, follow = read_sources()
    blocked = {p for f in follow for p in f["passage_ids"]}
    split_of = split_by_passage(qa_src, blocked)
    qa_rows = []
    for i, r in enumerate(qa_src, 1):
        qa_rows.append({"id": f"Q-{i:04d}", "question": r["question"],
                        "answer": r["answer"], "passage_id": r["passage_id"],
                        "doc_id": r["doc_id"], "reply": r["reply"],
                        "split": split_of.get(r["passage_id"], "train")})
    sysmsg = {"role": "system", "content": data.SYSTEM_PROMPT}
    chats = []
    for r in qa_rows:
        chats.append({"messages": [sysmsg,
                                   {"role": "user", "content": r["question"]},
                                   {"role": "assistant", "content": r["reply"]}],
                      "source": r["passage_id"], "kind": "answer",
                      "split": r["split"], "qa_id": r["id"]})
    for f in follow:
        (t1, t2) = f["turns"]
        chats.append({"messages": [sysmsg,
                                   {"role": "user", "content": t1["user"]},
                                   {"role": "assistant",
                                    "content": t1["assistant"]},
                                   {"role": "user", "content": t2["user"]},
                                   {"role": "assistant",
                                    "content": t2["assistant"]}],
                      "source": f["passage_ids"][1], "kind": "followup",
                      "split": "train"})
    for _, question in refusal_prompts():
        chats.append({"messages": [sysmsg,
                                   {"role": "user", "content": question},
                                   {"role": "assistant",
                                    "content": data.REFUSAL}],
                      "source": None, "kind": "refusal", "split": "train"})
    for i, c in enumerate(chats, 1):
        c["id"] = f"C-{i:04d}"
    # write
    for folder, rows, keys in (
            ("qa", qa_rows, ("id", "question", "answer", "passage_id",
                             "doc_id")),
            ("chats", chats, ("id", "messages", "source", "kind"))):
        (FILES / folder).mkdir(parents=True, exist_ok=True)
        for split in data.SPLITS:
            with open(FILES / folder / f"{split}.jsonl", "w",
                      encoding="utf-8", newline="\n") as fh:
                for r in rows:
                    if r["split"] == split:
                        fh.write(json.dumps({k: r[k] for k in keys},
                                            ensure_ascii=True) + "\n")
    gold = gold_questions()
    with open(FILES / "questions.jsonl", "w", encoding="utf-8",
              newline="\n") as fh:
        for q in gold:
            fh.write(json.dumps(q, ensure_ascii=True) + "\n")
    return stats(qa_rows, chats, gold)


def stats(qa_rows: list[dict], chats: list[dict], gold: list[dict]
          ) -> dict[str, Any]:
    golds = [(q["id"], content(q["question"])) for q in gold]
    worst = max(((jaccard(content(r["question"]), g), r["id"], gid)
                 for r in qa_rows for gid, g in golds))
    users = [m["content"] for c in chats for m in c["messages"]
             if m["role"] == "user"]
    worst_chat = max(jaccard(content(u), g) for u in users for _, g in golds)
    replies = [m["content"] for c in chats for m in c["messages"]
               if m["role"] == "assistant"]
    style_fail = sum(not data.check_style(t)["ok"] for t in replies)
    pas = {p["id"]: p for p in data.passages()}
    docs_by_split = {s: len({r["doc_id"] for r in qa_rows if r["split"] == s})
                     for s in data.SPLITS}
    words = lambda xs: {"min": min(xs), "median": sorted(xs)[len(xs) // 2],
                        "max": max(xs), "mean": round(sum(xs) / len(xs), 1)}
    return {
        "qa": {
            "count": len(qa_rows),
            "splits": dict(Counter(r["split"] for r in qa_rows)),
            "documents": len({r["doc_id"] for r in qa_rows}),
            "documents_by_split": docs_by_split,
            "passages": len({r["passage_id"] for r in qa_rows}),
            "passages_by_split": {s: len({r["passage_id"] for r in qa_rows
                                          if r["split"] == s})
                                  for s in data.SPLITS},
            "public_share": round(sum(
                data_audience(r["doc_id"]) == "public" for r in qa_rows)
                / len(qa_rows), 3),
            "question_words": words([len(r["question"].split())
                                     for r in qa_rows]),
            "answer_words": words([len(r["answer"].split())
                                   for r in qa_rows]),
            "max_jaccard_to_gold": {"value": round(worst[0], 3),
                                    "qa_id": worst[1], "gold_id": worst[2]},
            "passage_leak": len({r["passage_id"] for r in qa_rows
                                 if r["split"] == "train"} &
                                {r["passage_id"] for r in qa_rows
                                 if r["split"] != "train"}),
            "unknown_passages": sum(r["passage_id"] not in pas
                                    for r in qa_rows),
        },
        "chats": {
            "count": len(chats),
            "splits": dict(Counter(c["split"] for c in chats)),
            "kinds": dict(Counter(c["kind"] for c in chats)),
            "kinds_by_split": {s: dict(Counter(c["kind"] for c in chats
                                               if c["split"] == s))
                               for s in data.SPLITS},
            "two_user_turns": sum(sum(m["role"] == "user"
                                      for m in c["messages"]) == 2
                                  for c in chats),
            "assistant_replies": len(replies),
            "replies_failing_style": style_fail,
            "reply_words": words([len(" ".join(t.splitlines()[:-1]).split())
                                  for t in replies]),
            "max_jaccard_user_to_gold": round(worst_chat, 3),
        },
        "questions": {
            "count": len(gold),
            "types": dict(Counter(q["type"] for q in gold)),
            "with_passages": sum(bool(q["passage_ids"]) for q in gold),
            "passages_per_question": dict(Counter(
                len(q["passage_ids"]) for q in gold)),
        },
    }


_AUD: dict[str, str] = {}


def data_audience(doc_id: str) -> str:
    if not _AUD:
        _AUD.update({d["id"]: d["audience"] for d in data.handbook()})
    return _AUD[doc_id]


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
