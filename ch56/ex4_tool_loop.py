"""Answer 4: the tool loop of s1_tools.py, at most three steps, over
HTTP on the 20 cases of Chapter 19 (GPU, bfloat16, greedy)."""
import json
import time
from collections import Counter

from openai import OpenAI
from transformers.utils import get_json_schema

from ch19.agent import CASE_IDS, first_gold
from ch56.server import local_server
from lantern import data, shop

MODEL = "Qwen/Qwen3-0.6B"
TOOLS = [get_json_schema(f) for f in data.TOOLS]
CASES = {case["id"]: case for case in data.tool_calls()}
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


def run_tools(client, messages, max_steps=3):
    """Call tools until the model answers: (tools called, answer)."""
    called = []
    for _ in range(max_steps):
        msg = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS,
            temperature=0, max_tokens=160,
            extra_body=NO_THINKING).choices[0].message
        if not msg.tool_calls:
            return called, msg.content
        messages.append(msg.model_dump(exclude_none=True))
        for call in msg.tool_calls:
            called.append(call.function.name)
            try:
                result = shop.call(call.function.name,
                                   call.function.arguments)
            except Exception as error:     # malformed arguments
                result = {"error": str(error)}
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result)})
    return called, None


with local_server(MODEL, port=21567) as base:
    client = OpenAI(base_url=base + "/v1", api_key="not-needed")
    tally, start = Counter(), time.perf_counter()
    for case_id in CASE_IDS:
        case = CASES[case_id]
        called, answer = run_tools(client, list(case["messages"][:2]))
        gold, _ = first_gold(case)
        first = called[0] if called else None
        tally["first call right"] += first == gold
        tally["missed call"] += gold is not None and first is None
        tally["wrong tool"] += (gold is not None and first is not None
                                and first != gold)
        tally["needless call"] += gold is None and first is not None
        tally["answered within 3 steps"] += answer is not None
        tally["tool calls in all"] += len(called)
    seconds = (time.perf_counter() - start) / len(CASE_IDS)
print(dict(tally), f"{seconds:.1f} s per case")
