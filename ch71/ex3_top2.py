"""Answer to exercise 3: when the router is unsure (p < 0.8), run
the tools of its two most likely intents; score the ten tasks."""
from assistant_app import ORDER, router, say
from ch40.entities import extract
from ch63.desk import score
from lantern import shop


def look_up2(message):
    tops = router(message, top_k=2)
    intents = {tops[0]["label"]}
    if tops[0]["score"] < 0.8:
        intents.add(tops[1]["label"])
    facts = {}
    for e in extract([message])[0]:
        m = ORDER.fullmatch(e["text"])
        if e["type"] == "ORDER" and m:
            order = "LL-" + m.group(1)
            facts["get_order"] = shop.get_order(order)
            if "shipping" in intents:
                facts["track_parcel"] = shop.track_parcel(order)
            if intents & {"returns", "refund", "defect"}:
                facts["start_return"] = shop.start_return(order,
                                                          message)
        elif e["type"] == "PRODUCT" and "product_question" in intents:
            facts["product_info"] = shop.product_info(e["text"])
    return facts


r = score(lambda q: " ".join(say(k, v)
                             for k, v in look_up2(q).items()))
print(f"{r['right']}/{r['total']} right")
print(r["rows"][8]["answer"])
