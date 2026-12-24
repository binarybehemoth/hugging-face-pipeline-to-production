"""Chapter 63: the ten order-desk tasks and their scorer.

TASKS  (question, facts) pairs; an answer is right when it holds
       every fact (case ignored).
score(agent_run, tasks=TASKS, show=True, save=None) -> dict
       runs a smolagents agent (a fresh run per task) or any
       callable question -> answer; keys right, total, seconds,
       rows (task, question, ok, seconds, answer, steps, errors,
       calls, error_texts).
"""
import contextlib
import io
import json
import time

from lantern.show import cut, safe

TASKS = [  # (question, facts the answer must contain)
    ("What is the status of order LL-48201?", ["processing"]),
    ("Track the parcel for order LL-48225. Where was it"
     " scanned last?", ["chicago"]),
    ("How much does the Emberline Spark 2 Stove cost?", ["54"]),
    ("Can I still return order LL-48203?", ["64"]),
    ("Please start a return for order LL-48216 because the"
     " zipper broke. How much will I get back?", ["102"]),
    ("Which carrier delivered order LL-48231?", ["pinecrest"]),
    ("What does the Glowmoss Trailbeam 300 Headlamp cost?",
     ["39"]),
    ("What did I buy in order LL-48252?", ["gaiters"]),
    ("I want to return order LL-48206. Is that possible?",
     ["final sale"]),
    ("What is the total of order LL-48213?", ["76.95"]),
]


def score(agent_run, tasks=TASKS, show=True, save=None):
    """Run every task once; print one line per task if show."""
    rows, start = [], time.perf_counter()
    run = getattr(agent_run, "run", agent_run)  # or a callable
    for i, (question, facts) in enumerate(tasks, 1):
        t = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                answer = str(run(question))
        except Exception as e:                  # counts as wrong
            answer = f"{type(e).__name__}: {e}"
        ok = all(f in answer.lower() for f in facts)
        rows.append({"task": i, "question": question, "ok": ok,
                     "seconds": round(time.perf_counter() - t, 1),
                     "answer": answer, **trace(agent_run)})
        if show:
            r = rows[-1]
            print(f"{i:2} {'right' if ok else 'WRONG'}"
                  f" {r['seconds']:4.0f} s {r['steps']} steps"
                  f" {r['errors']} err  "
                  + cut(safe(" ".join(answer.split())), 31))
    if save:
        with open(save, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
    return {"right": sum(r["ok"] for r in rows),
            "total": len(rows),
            "seconds": round(time.perf_counter() - start, 1),
            "rows": rows}


def trace(agent):
    """Steps, errors and tool calls of an agent's last run."""
    memory = getattr(agent, "memory", None)
    steps = [s for s in getattr(memory, "steps", [])
             if type(s).__name__ == "ActionStep"]
    calls, errors = [], []
    for s in steps:
        names = [c.name for c in s.tool_calls or []]
        code = s.code_action    # code agent: the tools it names
        if code:
            names = [n for n in agent.tools if n + "(" in code]
        calls += [n for n in names if n != "final_answer"]
        if s.error:
            first = (str(s.error).strip().splitlines() or [""])[0]
            errors.append(type(s.error).__name__ + ": " + first)
    return {"steps": len(steps), "errors": len(errors),
            "calls": calls, "error_texts": errors}
