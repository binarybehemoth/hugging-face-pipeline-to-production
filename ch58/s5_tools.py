from transformers.utils import get_json_schema

from lantern import data, shop

TOOL = get_json_schema(shop.track_parcel)
TOOL["function"].pop("return")       # not part of OpenAI's format
TICKET = {"type": "json_schema", "json_schema": {
    "name": "ticket", "strict": True, "schema": {
        "type": "object", "required": ["intent", "order_id"],
        "properties": {"intent": {"enum": list(data.LABELS)},
                       "order_id": {"type": "string"}}}}}

def track(client, model, question, **extra):
    ask = [{"role": "system", "content": data.TOOL_SYSTEM_PROMPT},
           {"role": "user", "content": question}]
    return client.chat_completion(ask, model=model, tools=[TOOL],
                                  tool_choice="auto", **extra)

def fields(client, model, text, **extra):
    return client.chat_completion(
        [{"role": "user", "content": text}], model=model,
        response_format=TICKET, **extra)
