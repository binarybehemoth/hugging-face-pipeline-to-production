import json

from openai import OpenAI
from transformers.utils import get_json_schema

from ch56.server import local_server
from lantern import data, shop, show

MODEL = "Qwen/Qwen3-0.6B"
messages = [
    {"role": "system", "content": data.TOOL_SYSTEM_PROMPT},
    {"role": "user", "content": "Can you track order LL-48231?"}]
no_thinking = {"chat_template_kwargs": {"enable_thinking": False}}
with local_server(MODEL, port=21561, device="cpu",
                  dtype="float32") as base:
    client = OpenAI(base_url=base + "/v1", api_key="not-needed")

    def ask():
        reply = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0,
            tools=[get_json_schema(f) for f in data.TOOLS],
            max_tokens=120, extra_body=no_thinking)
        return reply.choices[0].message

    first = ask()
    call = first.tool_calls[0]
    name, args = call.function.name, call.function.arguments
    print(call.id[-12:], name, args)
    result = shop.call(name, args)
    messages += [first.model_dump(exclude_none=True),
                 {"role": "tool", "tool_call_id": call.id,
                  "content": json.dumps(result)}]
    show.say(show.safe(ask().content))
