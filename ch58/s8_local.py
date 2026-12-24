from huggingface_hub import InferenceClient
from openai import OpenAI

from ch56.server import local_server
from lantern import show, shop
from s5_tools import fields, track

MODEL = "Qwen/Qwen3-0.6B"
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}
ask = [{"role": "user",
        "content": "Name one thing to pack for rain."}]

with local_server(MODEL, 21580, device="cpu",
                  dtype="float32") as base:
    hf = InferenceClient(base_url=base)
    oai = OpenAI(base_url=base + "/v1", api_key="not-needed")
    for client in (hf, oai):
        out = client.chat.completions.create(
            model=MODEL, messages=ask, max_tokens=60,
            temperature=0, extra_body=NO_THINK)
        print(type(client).__name__, out.choices[0].finish_reason,
              out.usage.completion_tokens, "tokens")
    show.say(show.safe(out.choices[0].message.content))

    question = "Track my parcel for LL-48231, please."
    out = track(hf, MODEL, question, max_tokens=120,
                temperature=0, extra_body=NO_THINK)
    call = out.choices[0].message.tool_calls[0].function
    print(call.name, call.arguments)
    result = shop.call(call.name, call.arguments)
    print("tool says:", result["status"])
    out = fields(hf, MODEL, "Cancel LL-48213 before it ships.",
                 max_tokens=80, temperature=0,
                 extra_body=NO_THINK)
    print(show.cut(show.safe(out.choices[0].message.content), 64))

