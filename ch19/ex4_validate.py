# Answer to Exercise 4 of Chapter 19: run_tools with the arguments checked
# against each function's JSON schema before the call; the problem goes back
# to the model as the tool result. SmolLM2-360M-Instruct on the 20 cases.
# GPU, about 6 minutes.
import json

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import get_json_schema

import lantern.data
from ch19.agent import CASE_IDS, step, template_for
from lantern import shop

JSON_TYPES = {"string": str, "integer": int, "number": (int, float),
              "boolean": bool, "array": list, "object": dict}


def check_args(fn, args):
    """None when the arguments fit the schema, else the problem."""
    params = get_json_schema(fn)["function"]["parameters"]
    props, required = params["properties"], params.get("required", [])
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    problems = [f"missing {k!r}" for k in required if k not in args]
    problems += [f"unknown {k!r}" for k in args if k not in props]
    problems += [f"{k!r} must be {props[k]['type']}" for k, v in args.items()
                 if k in props and not isinstance(v, JSON_TYPES[props[k]["type"]])]
    return "; ".join(problems) or None


def run_tools_checked(model, tok, messages, tools, max_steps=3, log=None):
    template = template_for(tok)
    by_name = {f.__name__: f for f in tools}
    new = []
    for _ in range(max_steps):
        reply = step(model, tok, messages + new, tools, template)
        calls = [c for c in reply.get("tool_calls") or []
                 if isinstance(c.get("function"), dict)]
        new.append({"role": "assistant", "content": reply.get("content") or ""})
        if not calls:
            break
        new[-1]["tool_calls"] = calls
        for call in calls:
            name = call["function"].get("name")
            args = call["function"].get("arguments") or {}
            fn = by_name.get(str(name))
            problem = (f"unknown tool {name!r}" if fn is None
                       else check_args(fn, args))
            log.append((name, problem))
            try:
                result = {"error": problem} if problem else fn(**args)
            except Exception as e:
                result = {"error": f"{type(e).__name__}: {e}"}
            new.append({"role": "tool", "name": name,
                        "content": json.dumps(result)})
    return new


repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto")
gold = {c["id"]: c for c in lantern.data.tool_calls()}
calls = rejected = corrected = 0
for cid in CASE_IDS:
    log = []
    run_tools_checked(model, tok, gold[cid]["messages"][:2], shop.TOOLS, log=log)
    calls += len(log)
    bad = [i for i, (_, p) in enumerate(log) if p]
    rejected += len(bad)
    # corrected: a rejected call followed later by a call that passed the check
    corrected += sum(any(p is None for _, p in log[i + 1:]) for i in bad)
    if bad:
        print(cid, [(n, p) for n, p in log][:3])
print(f"calls {calls}, rejected {rejected}, followed by a valid call {corrected}")
