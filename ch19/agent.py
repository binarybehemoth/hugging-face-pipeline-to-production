"""The order desk's tool loop and its first-call score (Chapter 19).

run_tools(model, tok, messages, tools, max_steps=3) -> new messages
score_first_call(model, tok, cases) -> dict of counts
"""
import json
import time

from transformers.utils import get_json_schema

from lantern import shop

# The 20 gold cases of lantern.data.tool_calls(): 4 need no tool,
# 12 one call, 4 two calls.
CASE_IDS = ["TC-009", "TC-010", "TC-012", "TC-013",
            "TC-001", "TC-002", "TC-003", "TC-004", "TC-005",
            "TC-006", "TC-007", "TC-008", "TC-011", "TC-014",
            "TC-015", "TC-016",
            "TC-018", "TC-020", "TC-024", "TC-029"]

# Qwen3's response template: the fallback that `transformers serve`
# uses for model_type "qwen3" (transformers/cli/serving/utils.py),
# copied because that module is internal.
RESPONSE_TEMPLATE = {
    "defaults": {"role": "assistant"},
    "start_anchor": "<|im_start|>assistant\n",
    "fields": {
        "reasoning_content": {"open": "<think>", "close": "</think>",
                              "content": "text"},
        "tool_calls": {"open_pattern": "\\s*<tool_call>",
                       "close": "</tool_call>", "repeats": True,
                       "content": "json",
                       "transform": {"type": "function",
                                     "function": "{content}"}},
        "content": {"close_pattern": "\\s*(?:<\\|im_end\\|>|"
                                     "<\\|endoftext\\|>|<\\|eot_id\\|>)",
                    "content": "text"},
    },
}


def describe_tools(tools):
    """The schemas as text, for a template that ignores `tools=`."""
    lines = "\n".join(json.dumps(get_json_schema(f)) for f in tools)
    return ("\n\n# Tools\n\nYou may call one or more functions. "
            "Their signatures are within <tools></tools> XML tags:"
            "\n<tools>\n" + lines + "\n</tools>\n\nFor each function "
            "call, return a json object within <tool_call></tool_call>"
            ' XML tags:\n<tool_call>\n{"name": <function-name>, '
            '"arguments": <args-json-object>}\n</tool_call>')


def prompt_for(tok, messages, tools):
    """Render with the tools: in the template if it reads `tools`,
    else in the system message; thinking off where switchable."""
    kw = {"add_generation_prompt": True, "return_tensors": "pt"}
    if "enable_thinking" in tok.chat_template:
        kw["enable_thinking"] = False
    if "tools" in tok.chat_template:
        return tok.apply_chat_template(messages, tools=tools, **kw)
    sys_first = messages[0]["role"] == "system"
    head = messages[0]["content"] if sys_first else ""
    rest = messages[1:] if sys_first else messages
    system = {"role": "system",
              "content": head + describe_tools(tools)}
    return tok.apply_chat_template([system] + rest, **kw)


def template_for(tok, template=None):
    """The parsing template: given, the tokenizer's own, or Qwen3's."""
    return (template or getattr(tok, "response_template", None)
            or RESPONSE_TEMPLATE)


def step(model, tok, messages, tools, template, n=160):
    enc = prompt_for(tok, messages, tools).to(model.device)
    out = model.generate(**enc, max_new_tokens=n, do_sample=False)
    text = tok.decode(out[0, enc["input_ids"].shape[1]:])
    prefix = tok.decode(enc["input_ids"][0])
    try:            # parse the decoded text, not the token ids
        return tok.parse_response(text, schema=template,
                                  prefix=prefix, tools=tools)
    except ValueError as e:              # a call that is not JSON
        return {"role": "assistant", "content": text,
                "error": str(e).splitlines()[0]}


def run_tools(model, tok, messages, tools, max_steps=3,
              template=None):
    template = template_for(tok, template)
    by_name = {f.__name__: f for f in tools}
    new = []
    for _ in range(max_steps):
        reply = step(model, tok, messages + new, tools, template)
        calls = [c for c in reply.get("tool_calls") or []
                 if isinstance(c.get("function"), dict)]
        new.append({"role": "assistant",
                    "content": reply.get("content") or ""})
        if not calls:                    # a plain answer: done
            break
        new[-1]["tool_calls"] = calls
        for call in calls:               # the program runs them
            name = call["function"].get("name")
            args = call["function"].get("arguments") or {}
            fn = by_name.get(str(name))
            try:
                result = (fn(**args) if fn else
                          {"error": f"unknown tool {name!r}"})
            except Exception as e:       # bad arguments, say
                result = {"error": f"{type(e).__name__}: {e}"}
            new.append({"role": "tool", "name": name,
                        "content": json.dumps(result)})
    return new


def first_gold(case):
    for m in case["messages"]:
        for call in m.get("tool_calls") or []:
            f = call["function"]
            return f["name"], f["arguments"]
    return None, None


def norm(value):
    return str(value).lower().replace(" ", "")


def score_first_call(model, tok, cases, system=None,
                     template=None):
    template = template_for(tok, template)
    keys = ["right_tool", "right_args", "missed_call",
            "needless_call", "wrong_tool", "unparsable"]
    res = {"cases": len(cases)} | dict.fromkeys(keys, 0)
    res["by_kind"] = {}
    t0 = time.perf_counter()
    for case in cases:
        msgs = case["messages"][:2]              # system, user
        if system:
            msgs = [{"role": "system", "content": system},
                    msgs[1]]
        reply = step(model, tok, msgs, shop.TOOLS, template)
        f = (reply.get("tool_calls") or [{}])[0].get("function")
        f = f if isinstance(f, dict) else {}
        got, args = f.get("name"), f.get("arguments")
        gold, gold_args = first_gold(case)
        ok = got == gold
        res["right_tool"] += ok
        res["right_args"] += ok and (gold is None or (
            isinstance(args, dict) and all(
                norm(args.get(k)) == norm(v)
                for k, v in gold_args.items() if k != "reason")))
        res["missed_call"] += gold is not None and got is None
        res["needless_call"] += gold is None and got is not None
        res["wrong_tool"] += bool(gold and got) and got != gold
        res["unparsable"] += "error" in reply
        kind = res["by_kind"].setdefault(case["kind"], [0, 0])
        kind[0] += ok
        kind[1] += 1
    seconds = time.perf_counter() - t0
    res["seconds_per_case"] = round(seconds / len(cases), 1)
    return res
