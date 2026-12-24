"""Chapter 71: Lantern, the shop's assistant, as a local chat app.

look_up(message): the program picks the tools and runs them;
say(name, result): one fixed sentence per tool result;
respond(message, history): tools, else a person, else the tuned
1.7B behind llama.cpp; demo: the ChatInterface (not launched).
"""
import re

import gradio as gr
from openai import OpenAI
from transformers import pipeline

from ch38.router import ensure_router
from ch40.entities import extract
from lantern import data, shop

SERVER = "http://127.0.0.1:21711/v1"        # llama serve, 71.6
TOOLS = ("get_order", "track_parcel", "start_return",
         "product_info")
ORDER = re.compile(r"(?:LL)?-?(\d{5})", re.IGNORECASE)
router = pipeline("text-classification",
                  model=str(ensure_router()), device="cpu")


def look_up(message):
    """Router intent + entity spans choose the tools; run them."""
    top = router(message)[0]
    intent = top["label"]
    facts = {"intent": intent, "p": round(top["score"], 2)}
    for e in extract([message])[0]:
        kind, m = e["type"], ORDER.fullmatch(e["text"])
        if kind == "ORDER" and m:
            order = "LL-" + m.group(1)
            facts["get_order"] = shop.get_order(order)
            if intent == "shipping":
                facts["track_parcel"] = shop.track_parcel(order)
            if intent in ("returns", "refund", "defect"):
                facts["start_return"] = shop.start_return(order,
                                                          message)
        elif kind == "PRODUCT" and intent == "product_question":
            facts["product_info"] = shop.product_info(e["text"])
    return facts


def say(name, r):
    """One fixed sentence per tool, written from its fields."""
    if "error" in r or "message" in r:      # unknown, or not yet
        return r.get("error") or r["message"]
    if name == "get_order":
        items = ", ".join(i["name"] for i in r["items"])
        return (f"Order {r['order_id']} is {r['status']}:"
                f" {items}; total USD {r['total']:.2f}.")
    if name == "track_parcel":
        s = r["last_scan"]
        return (f"{r['carrier']} {r['tracking']} is "
                f"{r['status'].replace('_', ' ')}; last scan"
                f" {s['place']}, {s['date']}.")
    if name == "start_return":
        return (f"Return {r['return_id']} started: about USD"
                f" {r['refund_estimate']:.2f} back. {r['label']}")
    stock = "in stock" if r["in_stock"] else "out of stock"
    return f"{r['name']}: USD {r['price']:.2f}, {stock}."


def text_of(content):     # str via the API, blocks from a page
    if isinstance(content, str):
        return content
    return " ".join(b["text"] for b in content if "text" in b)


def respond(message, history):
    facts = look_up(message)
    found = [say(k, v) for k, v in facts.items() if k in TOOLS]
    if found:                           # an order or a product
        return " ".join(found)
    if facts["p"] < 0.8:                # the router is unsure
        return "A person from the support desk will reply soon."
    msgs = [{"role": "system", "content": data.SYSTEM_PROMPT}]
    msgs += [{"role": m["role"], "content": text_of(m["content"])}
             for m in history]
    msgs.append({"role": "user", "content": message})
    client = OpenAI(base_url=SERVER, api_key="none")
    r = client.chat.completions.create(
        model="lantern", messages=msgs, temperature=0,
        max_tokens=96)
    return r.choices[0].message.content.strip()


demo = gr.ChatInterface(respond, title="Lantern",
                        description="Larch & Lantern support")
