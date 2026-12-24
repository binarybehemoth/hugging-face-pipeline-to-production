"""Make files/tool_calls.jsonl: 240 tool-calling conversations in the
Transformers chat-template format.

    python make_tool_calls.py      (after make_orders.py and make_chats.py)

An assistant turn that calls a tool carries
    "tool_calls": [{"type": "function",
                    "function": {"name": ..., "arguments": {...}}}]
and is followed by {"role": "tool", "name": ..., "content": "<json>"}
holding exactly what lantern.shop returns for that call; the last turn
is the assistant's answer, written by rule from the results.
    none  60   policy questions answered directly (house style, tagged)
    one  140   get_order 35, track_parcel 40, product_info 40,
               start_return 25
    two   40   get_order + start_return 10, get_order + track_parcel 10,
               track_parcel + product_info 8, product_info twice 12
"""

from __future__ import annotations

import datetime as dt
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

from lantern import data, shop  # noqa: E402
import make_tickets as mt  # noqa: E402

OUT = HERE.parent / "files" / "tool_calls.jsonl"
SEED = 240
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
REASONS = ["it did not fit", "I changed my mind", "the zipper broke",
           "it is too heavy for my trips", "the wrong color was sent",
           "it stopped working", "I ordered two by mistake",
           "it arrived damaged"]
MISSES = ["kayak paddle", "bike helmet", "climbing rope", "ski goggles",
          "fishing rod"]

ASK_ORDER = ["What's the status of my order {oid}?",
             "Can you tell me what's happening with {oid}?",
             "Has order {oid} shipped yet?",
             "what did I order in {oid}? I forgot",
             "Could you look up order {oid} for me?",
             "Is my order {oid} on its way?"]
ASK_TRACK = ["Where is my parcel for {oid}?", "Can you track order {oid}?",
             "When will {oid} arrive?",
             "tracking for {oid} hasn't changed in days, can you check?",
             "Where's my package? Order {oid}."]
ASK_PRODUCT = {
    "stock": ["Is the {q} in stock?", "do you have the {q} right now?"],
    "price": ["How much is the {q}?", "What does the {q} cost?"],
    "weight": ["How heavy is the {q}?", "What does the {q} weigh?"],
    "warranty": ["What warranty comes with the {q}?",
                 "How long is the warranty on the {q}?"],
    "rating": ["How do people rate the {q}?"],
}
ASK_RETURN = ["I'd like to return my order {oid}. Reason: {reason}.",
              "Please start a return for {oid}, {reason}.",
              "Can I send back {oid}? {Reason}."]
ASK_ORDER_RETURN = ["Can I still return the things from {oid}? {Reason}.",
                    "I want to send back what I got in {oid}, {reason}."]
ASK_ORDER_TRACK = ["What's in order {oid}, and where is it now?",
                   "Remind me what I ordered in {oid} and when it comes."]
ASK_TRACK_PRODUCT = ["{oid} still isn't here. Also, is the {q} in stock?",
                     "Where is {oid}? And do you have the {q} right now?"]
ASK_COMPARE = {"weight": "Which is lighter, the {a} or the {b}?",
               "price": "Which costs less, the {a} or the {b}?"}


def day(iso: str) -> str:
    d = dt.date.fromisoformat(iso)
    return f"{MONTHS[d.month - 1]} {d.day}"


def usd(x: float) -> str:
    return f"USD {x:,.2f}"


def items_text(items: list[dict]) -> str:
    names = [f"{i['qty']} x {i['name']}" if i["qty"] > 1 else i["name"]
             for i in items]
    return names[0] if len(names) == 1 else \
        ", ".join(names[:-1]) + " and " + names[-1]


def order_answer(o: dict) -> str:
    oid, s = o["order_id"], o["status"]
    if "error" in o:
        return f"I couldn't find that order. {o['error']}"
    if s == "processing":
        return (f"Order {oid} has not shipped yet; it is being prepared in "
                f"our warehouse. It holds {items_text(o['items'])}, total "
                f"{usd(o['total'])}.")
    if s == "shipped":
        return (f"Order {oid} shipped on {day(o['shipped'])} with "
                f"{o['carrier']} (tracking {o['tracking']}) and is expected "
                f"on {day(o['estimated_delivery'])}.")
    if s == "delivered":
        return (f"Order {oid} was delivered on {day(o['delivered'])}. It "
                f"held {items_text(o['items'])}, total {usd(o['total'])}.")
    if s == "returned":
        return (f"Order {oid} came back to us on {day(o['returned'])} "
                f"under a return.")
    return (f"Order {oid} was cancelled on {day(o['cancelled'])}, so "
            f"nothing was shipped.")


def track_answer(t: dict) -> str:
    if "error" in t:
        return f"I couldn't find that order. {t['error']}"
    if t["status"] == "processing":
        return ("It has not shipped yet. Orders placed by 13:00 PT on a "
                "business day ship the same day.")
    if t["status"] == "cancelled":
        return "That order was cancelled before it shipped."
    last = t["last_scan"]
    if "delivered" in t:
        return (f"{t['carrier']} delivered it on {day(t['delivered'])} in "
                f"{last['place']} (tracking {t['tracking']}).")
    if last["status"] == "exception":
        return (f"Your parcel ({t['carrier']}, {t['tracking']}) has a "
                f"delivery exception: {last['note']}. Reply with the full "
                f"address so we can sort it out with the carrier.")
    if t.get("stuck"):
        return (f"The last scan was on {day(last['date'])} in "
                f"{last['place']}, {t['business_days_since_last_scan']} "
                f"business days ago. That counts as stuck, so we will ask "
                f"{t['carrier']} for a trace, which takes up to 3 business "
                f"days.")
    status = last["status"].replace("_", " ")
    return (f"Your parcel is with {t['carrier']} (tracking {t['tracking']}): "
            f"{status} in {last['place']} on {day(last['date'])}, expected on "
            f"{day(t['estimated_delivery'])}.")


def product_answer(p: dict, aspect: str, query: str) -> str:
    if "error" in p:
        s = p["suggestions"]
        return (f"I couldn't find \"{query}\" in our catalog. The closest "
                f"products are {s[0]}, {s[1]} and {s[2]}.")
    name = p["name"]
    pl = plural(name)
    is_, has = ("are", "have") if pl else ("is", "has")
    tail = (f" {'They are' if pl else 'It is'} a clearance item, so "
            f"{'they are' if pl else 'it is'} final sale."
            if p["clearance"] else "")
    if aspect == "stock":
        if p["in_stock"]:
            return (f"Yes, the {name} {is_} in stock ({p['stock']} left) at "
                    f"{usd(p['price'])}.{tail}")
        return f"The {name} {is_} out of stock right now."
    if aspect == "price":
        return f"The {name} {'cost' if pl else 'costs'} {usd(p['price'])}.{tail}"
    if aspect == "weight":
        return f"The {name} {'weigh' if pl else 'weighs'} {p['weight_g']:,} g."
    if aspect == "warranty":
        w = p["warranty"]
        if w == "none":
            return f"The {name} {has} no warranty: a consumable has none."
        return f"The {name} {'come' if pl else 'comes'} with a {w} warranty."
    r = p["rating"]
    return (f"The {name} {is_} rated {r} out of 5." if r is not None
            else f"The {name} {has} no rating yet.")


def plural(name: str) -> bool:
    return any(w in name.split() for w in mt.PLURAL)


def return_answer(r: dict) -> str:
    if "error" in r:  # the desk's own explanation says it best
        return r["error"]
    deduct = r["return_shipping_deduction"]
    cost = (f"with {usd(deduct)} return shipping deducted" if deduct
            else "with nothing deducted")
    return (f"Return {r['return_id']} is open for {items_text([{'qty': 1, 'name': n} for n in r['items']])}. "
            f"A prepaid Pinecrest Parcel label is on its way to the address "
            f"on the order. The refund estimate is {usd(r['refund_estimate'])}, "
            f"{cost}, paid within 5 business days after the parcel reaches "
            f"us.")


def call_turn(name: str, args: dict) -> list[dict]:
    result = shop.call(name, args)
    return [{"role": "assistant",
             "tool_calls": [{"type": "function",
                             "function": {"name": name, "arguments": args}}]},
            {"role": "tool", "name": name,
             "content": json.dumps(result, ensure_ascii=True)}], result


def written_id(rng: random.Random, oid: str) -> str:
    r = rng.random()
    return oid if r < 0.8 else (oid.lower() if r < 0.9 else
                                oid.replace("-", ""))


def query_for(rng: random.Random, p: dict) -> str:
    q = rng.choice(mt.product_forms(p))
    return q.lower() if rng.random() < 0.3 else q


def build() -> dict[str, Any]:
    rng = random.Random(SEED)
    sysmsg = {"role": "system", "content": data.TOOL_SYSTEM_PROMPT}
    orders = list(shop.ORDERS.values())
    by = lambda *st: [o for o in orders if o["status"] in st]
    products = [p for p in data.products()
                if not any(x in p["name"] for x in mt.SIDELINE)]
    convs: list[tuple[str, list[str], list[dict]]] = []

    def add(kind: str, user: str, steps: list[tuple[str, dict]],
            final: Any) -> None:
        msgs = [sysmsg, {"role": "user", "content": user}]
        results = []
        for name, args in steps:
            turn, res = call_turn(name, args)
            msgs.extend(turn)
            results.append(res)
        text = final(*results) if callable(final) else final
        msgs.append({"role": "assistant", "content": text})
        convs.append((kind, [n for n, _ in steps], msgs))

    # one call: get_order
    for o in rng.sample(orders, 35):
        oid = written_id(rng, o["order_id"])
        add("one", rng.choice(ASK_ORDER).format(oid=oid),
            [("get_order", {"order_id": o["order_id"]})], order_answer)
    # one call: track_parcel
    pool = (by("shipped") + rng.sample(by("delivered"), 16) +
            rng.sample(by("processing"), 5) + rng.sample(by("cancelled"), 3)
            + rng.sample(by("returned"), 2))
    for o in pool:
        oid = written_id(rng, o["order_id"])
        add("one", rng.choice(ASK_TRACK).format(oid=oid),
            [("track_parcel", {"order_id": o["order_id"]})], track_answer)
    # one call: product_info
    aspects = [a for a in ASK_PRODUCT for _ in range(8)]
    rng.shuffle(aspects)
    for k, aspect in enumerate(aspects):
        if k < 4:
            q = MISSES[k]
        else:
            q = query_for(rng, rng.choice(products))
        add("one", rng.choice(ASK_PRODUCT[aspect]).format(q=q),
            [("product_info", {"name": q})],
            lambda p, a=aspect, q=q: product_answer(p, a, q))
    # one call: start_return
    pool = (rng.sample(by("delivered"), 15) + rng.sample(by("processing"), 3)
            + rng.sample(by("shipped"), 4) + rng.sample(by("cancelled"), 2)
            + rng.sample(by("returned"), 1))
    for o in pool:
        reason = rng.choice(REASONS)
        oid = written_id(rng, o["order_id"])
        user = rng.choice(ASK_RETURN).format(oid=oid, reason=reason,
                                             Reason=reason.capitalize())
        add("one", user, [("start_return", {"order_id": o["order_id"],
                                            "reason": reason})],
            return_answer)
    # two calls: get_order, then start_return
    for o in rng.sample(by("delivered"), 10):
        reason = rng.choice(REASONS)
        user = rng.choice(ASK_ORDER_RETURN).format(
            oid=written_id(rng, o["order_id"]), reason=reason,
            Reason=reason.capitalize())
        add("two", user, [("get_order", {"order_id": o["order_id"]}),
                          ("start_return", {"order_id": o["order_id"],
                                            "reason": reason})],
            lambda o_, r: return_answer(r))
    # two calls: get_order, then track_parcel
    for o in rng.sample(by("shipped"), 10):
        user = rng.choice(ASK_ORDER_TRACK).format(
            oid=written_id(rng, o["order_id"]))
        add("two", user, [("get_order", {"order_id": o["order_id"]}),
                          ("track_parcel", {"order_id": o["order_id"]})],
            lambda o_, t: f"It holds {items_text(o_['items'])}. "
                          + track_answer(t))
    # two calls: track_parcel, then product_info
    for o in rng.sample(by("shipped"), 8):
        q = query_for(rng, rng.choice(products))
        user = rng.choice(ASK_TRACK_PRODUCT).format(
            oid=written_id(rng, o["order_id"]), q=q)
        add("two", user, [("track_parcel", {"order_id": o["order_id"]}),
                          ("product_info", {"name": q})],
            lambda t, p, q=q: track_answer(t) + " "
            + product_answer(p, "stock", q))
    # two calls: product_info twice (compare)
    for k in range(12):
        aspect = "weight" if k % 2 == 0 else "price"
        cat = rng.choice(sorted({p["category"] for p in products}))
        a, b = rng.sample([p for p in products if p["category"] == cat], 2)
        qa_, qb = query_for(rng, a), query_for(rng, b)
        key = "weight_g" if aspect == "weight" else "price"

        def compare(pa: dict, pb: dict, key: str = key,
                    aspect: str = aspect) -> str:
            lo, hi = sorted([pa, pb], key=lambda p: (p[key], p["name"]))
            pl = plural(lo["name"])
            if aspect == "weight":
                return (f"The {lo['name']} {'are' if pl else 'is'} lighter: "
                        f"{lo['weight_g']:,} g against {hi['weight_g']:,} g "
                        f"for the {hi['name']}.")
            if lo["price"] == hi["price"]:
                return (f"They cost the same: {usd(lo['price'])} each.")
            return (f"The {lo['name']} {'cost' if pl else 'costs'} less: "
                    f"{usd(lo['price'])} against {usd(hi['price'])} for the "
                    f"{hi['name']}.")
        add("two", ASK_COMPARE[aspect].format(a=qa_, b=qb),
            [("product_info", {"name": qa_}), ("product_info", {"name": qb})],
            compare)
    # no tool: policy questions, answered in the house style
    pool = [c for c in data.chats("train") if c["kind"] == "answer"]
    public = {d["id"] for d in data.handbook("public")}
    pool = [c for c in pool if c["source"].split("#")[0] in public]
    for c in rng.sample(pool, 60):
        add("none", c["messages"][1]["content"], [],
            c["messages"][2]["content"])
    rng.shuffle(convs)
    rows = []
    for i, (kind, used, msgs) in enumerate(convs, 1):
        rows.append({"id": f"TC-{i:03d}", "messages": msgs,
                     "tools_used": used, "kind": kind})
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
    calls = Counter(n for r in rows for n in r["tools_used"])
    errors = sum("error" in json.loads(m["content"])
                 for r in rows for m in r["messages"] if m["role"] == "tool")
    return {"count": len(rows), "kinds": dict(Counter(r["kind"] for r in rows)),
            "calls": dict(calls), "tool_results_with_error": errors,
            "final_words": mt._lengths([len(r["messages"][-1]["content"]
                                            .split()) for r in rows])}


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
