"""Check the hand-written source files in build/qa_source.

    python check_source.py hb-007          one document, every problem
    python check_source.py                 all documents, a status table

A source file build/qa_source/hb-NNN.jsonl holds one JSON object per
line, of two kinds:

  {"kind": "qa", "passage_id": "hb-007#3", "question": "...",
   "answer": "...", "reply": "...\\n[hb-007]"}
  {"kind": "followup", "passage_ids": ["hb-007#2", "hb-007#3"],
   "turns": [{"user": "...", "assistant": "...\\n[hb-007]"},
             {"user": "...", "assistant": "...\\n[hb-007]"}]}

"answer" is the plain answer of the pair (lantern.data.qa); "reply" is
the same answer rewritten in the house style (lantern.data.chats). The
targets per document (questions and follow-ups) come from target().
Errors make the exit code 1; warnings are for a second look.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from lantern import data  # noqa: E402

SOURCE = HERE / "qa_source"
GOLD = HERE / "gold_questions.json"
STOP = set("""a an the and or of to in on for with is are was be it its
i my me we our you your do does did can could should would will what
when where which who how if at by from as that this there their they
have has had not no yes any some so up out about into than then but
much many long get got still just only also""".split())


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.'][a-z0-9]+)*", text.lower())


def content(text: str) -> set[str]:
    return {w for w in words(text) if w not in STOP}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def longest_run(a: list[str], b: list[str]) -> int:
    """Length of the longest common run of words."""
    best = 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def sentences(text: str) -> int:
    return len(re.findall(r"[.!?]+(?=\s|$)", text.strip())) or 1


def targets() -> dict[str, tuple[int, int]]:
    """{doc id: (questions, follow-ups)}: 10 to 20 questions by length,
    900 in all; 3 follow-ups for the 30 longest documents, else 2."""
    docs = data.handbook()
    w = {d["id"]: d["words"] for d in docs}
    lo, hi = min(w.values()), max(w.values())
    raw = {k: 10 + 10 * (v - lo) / (hi - lo) for k, v in w.items()}
    n = {k: int(v) for k, v in raw.items()}
    order = sorted(raw, key=lambda k: (-(raw[k] - n[k]), k))
    i = 0
    while sum(n.values()) < 900:
        k = order[i % len(order)]
        if n[k] < 20:
            n[k] += 1
        i += 1
    longest = set(sorted(w, key=lambda k: (-w[k], k))[:30])
    return {k: (n[k], 3 if k in longest else 2) for k in sorted(w)}


def check(doc_id: str, verbose: bool = True) -> tuple[int, int, int, int]:
    """(errors, warnings, questions, follow-ups) of one source file."""
    want_q, want_f = targets()[doc_id]
    path = SOURCE / f"{doc_id}.jsonl"
    if not path.exists():
        if verbose:
            print(f"{doc_id}: no file yet (want {want_q} qa, "
                  f"{want_f} followups)")
        return 0, 0, 0, 0
    passages = {p["id"]: p for p in data.passages()
                if p["doc_id"] == doc_id}
    gold = [q for q in json.loads(GOLD.read_text(encoding="utf-8"))]
    gold_sets = [(q["id"], content(q["question"])) for q in gold]
    errors: list[str] = []
    warns: list[str] = []
    seen: list[tuple[int, set[str]]] = []
    n_q = n_f = 0
    raw = path.read_bytes()
    if any(b > 127 for b in raw):
        errors.append("file has non-ASCII bytes")
    if b"\r" in raw:
        errors.append("file has CR line ends")
    lines = raw.decode("utf-8", "replace").split("\n")
    for ln, line in enumerate(lines, 1):
        if not line.strip():
            continue
        where = f"line {ln}"
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"{where}: bad JSON ({e})")
            continue
        flat = json.dumps(rec)
        for bad, why in (("--", "'--'"), ("$", "'$'"), ("\\t", "a tab")):
            if bad in flat:
                errors.append(f"{where}: contains {why}")
        kind = rec.get("kind")
        if kind == "qa":
            n_q += 1
            pid, q = rec.get("passage_id", ""), rec.get("question", "")
            a, r = rec.get("answer", ""), rec.get("reply", "")
            if pid not in passages:
                errors.append(f"{where}: passage_id {pid!r} is not a "
                              f"passage of {doc_id}")
                continue
            ptext = passages[pid]["text"]
            if not 3 <= len(q.split()) <= 60:
                errors.append(f"{where}: question has "
                              f"{len(q.split())} words")
            if not q.rstrip().endswith("?"):
                warns.append(f"{where}: question does not end in '?'")
            if not 4 <= len(a.split()) <= 60:
                errors.append(f"{where}: answer has {len(a.split())} "
                              "words (4 to 60)")
            if sentences(a) > 2:
                errors.append(f"{where}: answer has {sentences(a)} "
                              "sentences (1 or 2)")
            run = longest_run(words(q), words(ptext))
            if run >= 8:
                errors.append(f"{where}: question copies {run} words "
                              "of the passage")
            elif run >= 6:
                warns.append(f"{where}: question shares {run} words "
                             "in a row with the passage")
            if longest_run(words(a), words(ptext)) >= 14:
                warns.append(f"{where}: answer copies a long run of "
                             "the passage")
            cq = content(q)
            for gid, gs in gold_sets:
                j = jaccard(cq, gs)
                if j >= 0.5:
                    errors.append(f"{where}: too close to gold "
                                  f"question {gid} ({j:.2f})")
                elif j >= 0.4:
                    warns.append(f"{where}: close to gold question "
                                 f"{gid} ({j:.2f})")
            for other_ln, s in seen:
                if jaccard(cq, s) >= 0.7:
                    warns.append(f"{where}: near-duplicate of the "
                                 f"question on line {other_ln}")
            seen.append((ln, cq))
            style = data.check_style(r)
            if not style["ok"]:
                failed = [k for k, v in style.items() if not v]
                errors.append(f"{where}: reply fails house style "
                              f"{failed}")
            if data.source_tag(r) != doc_id:
                errors.append(f"{where}: reply tag is not [{doc_id}]")
            body = " ".join(r.strip().splitlines()[:-1])
            if body.strip() == a.strip():
                warns.append(f"{where}: reply is the answer unchanged")
        elif kind == "followup":
            n_f += 1
            pids = rec.get("passage_ids", [])
            turns = rec.get("turns", [])
            if len(pids) != 2 or any(p not in passages for p in pids):
                errors.append(f"{where}: passage_ids must be two "
                              f"passages of {doc_id}")
            if len(turns) != 2:
                errors.append(f"{where}: a followup has 2 turns")
                continue
            for t in turns:
                if not t.get("user", "").strip():
                    errors.append(f"{where}: empty user turn")
                style = data.check_style(t.get("assistant", ""))
                if not style["ok"]:
                    failed = [k for k, v in style.items() if not v]
                    errors.append(f"{where}: assistant fails house "
                                  f"style {failed}")
                if data.source_tag(t.get("assistant", "")) != doc_id:
                    errors.append(f"{where}: tag is not [{doc_id}]")
        else:
            errors.append(f"{where}: kind must be 'qa' or 'followup'")
    if n_q != want_q:
        warns.append(f"{n_q} qa pairs, target {want_q}")
    if n_f != want_f:
        warns.append(f"{n_f} followups, target {want_f}")
    used = {json.loads(l)["passage_id"] for l in lines if l.strip()
            and '"kind": "qa"' in l and '"passage_id"' in l} \
        if not errors else set()
    if used and len(used) < min(len(passages), 3):
        warns.append(f"only {len(used)} passages used")
    if verbose:
        for e in errors:
            print(f"{doc_id} ERROR {e}")
        for w in warns:
            print(f"{doc_id} warn  {w}")
        print(f"{doc_id}: {n_q}/{want_q} qa, {n_f}/{want_f} followups, "
              f"{len(errors)} errors, {len(warns)} warnings")
    return len(errors), len(warns), n_q, n_f


def main() -> int:
    if len(sys.argv) > 1:
        bad = 0
        for doc_id in sys.argv[1:]:
            bad += check(doc_id)[0]
        return 1 if bad else 0
    total = [0, 0, 0, 0]
    for doc_id, (wq, wf) in targets().items():
        e, w, q, f = check(doc_id, verbose=False)
        state = "missing" if q == 0 and f == 0 else (
            "ERRORS" if e else ("ok" if (q, f) == (wq, wf) else "partial"))
        print(f"{doc_id}  {q:2d}/{wq:2d} qa  {f}/{wf} fu  {e:2d} err  "
              f"{w:2d} warn  {state}")
        for i, v in enumerate((e, w, q, f)):
            total[i] += v
    print(f"all: {total[2]} qa, {total[3]} followups, {total[0]} errors,"
          f" {total[1]} warnings")
    return 1 if total[0] else 0


if __name__ == "__main__":
    sys.exit(main())
