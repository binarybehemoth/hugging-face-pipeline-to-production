# Answer to Exercise 1 of Chapter 19: a fifth tool, cancel_order, beside the
# four of lantern.shop (which is never edited). GPU, about 1 minute.
import json

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import get_json_schema

import lantern.data
from ch19.agent import run_tools
from lantern import shop, show


def cancel_order(order_id: str) -> dict:
    """Cancel an order that has not shipped yet.

    Args:
        order_id: The order id, for example "LL-48213".

    Returns:
        The canceled order and the refund in USD, or {"error": ...}.
    """
    order = shop.get_order(order_id)
    if "error" in order:
        return order
    if order["status"] != "processing":
        return {"error": f"Order {order_id} is {order['status']}; "
                         "only orders still processing can be canceled."}
    return {"order_id": order_id, "status": "canceled",
            "refund": order["total"]}


print(json.dumps(get_json_schema(cancel_order)["function"]["parameters"]))
repo = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto")
tools = shop.TOOLS + [cancel_order]
for question in ("Please cancel order LL-48208, I ordered the wrong size.",
                 "Cancel LL-48213 please.",
                 "I changed my mind about LL-48244. Can you stop it?"):
    msgs = [{"role": "system", "content": lantern.data.TOOL_SYSTEM_PROMPT},
            {"role": "user", "content": question}]
    new = run_tools(model, tok, msgs, tools)
    calls = [c["function"] for m in new for c in m.get("tool_calls", [])]
    show.say(f"Q: {question}")
    show.say(f"   calls: {calls}")
    show.say(f"   A: {show.safe(new[-1]['content'])[:200]}")
