"""The order desk of Larch & Lantern, for tool-calling examples.

    from lantern import shop
    shop.get_order("LL-48213")          # the order as a dict
    shop.call("track_parcel", {"order_id": "LL-48225"})
    tokenizer.apply_chat_template(messages, tools=shop.TOOLS, ...)

ORDERS holds 60 fixed orders (LL-48201 to LL-48260) from
files/orders.json. The four tools are plain functions with type hints
and Google-style docstrings, so transformers.utils.get_json_schema can
build their schemas. Unknown ids return {"error": ...}; nothing is
ever written to disk. The 30-day rule is checked against TODAY.
"""

from __future__ import annotations

import datetime as _dt
import difflib
import json
import re
from pathlib import Path
from typing import Any

TODAY = "2026-12-01"
"""The fixed date of the order desk (a Tuesday)."""

_FILE = Path(__file__).resolve().parent / "files" / "orders.json"
with open(_FILE, encoding="utf-8") as _f:
    ORDERS: dict[str, dict[str, Any]] = {
        o["order_id"]: o for o in json.load(_f)}
"""The 60 orders by id: status, items, carrier, tracking, dates."""

_HOLIDAYS = {"2026-01-01", "2026-05-25", "2026-07-04", "2026-09-07",
             "2026-11-26", "2026-12-25"}
_FREE_REASONS = re.compile(
    r"defect|faulty|broke|broken|damag|crack|leak|tear|torn|ripped|"
    r"not work|doesn'?t work|stopped|dead|wrong (item|size|color|colour"
    r"|product)|sent the wrong|missing part", re.I)


def _copy(x: Any) -> Any:
    return json.loads(json.dumps(x))


def _norm_id(order_id: str) -> str:
    """Accept LL-48213, ll48213, #48213 or 48213."""
    digits = re.sub(r"\D", "", str(order_id))
    return f"LL-{digits}" if digits else str(order_id).strip()


def _unknown(order_id: str) -> dict[str, Any]:
    return {"error": f"No order {order_id!s} found. Order ids look like "
                     "LL-48213."}


def _business_days(start: str, end: str) -> int:
    """Business days after start up to and including end."""
    d0 = _dt.date.fromisoformat(start)
    d1 = _dt.date.fromisoformat(end)
    n = 0
    while d0 < d1:
        d0 += _dt.timedelta(days=1)
        if d0.weekday() < 5 and d0.isoformat() not in _HOLIDAYS:
            n += 1
    return n


def get_order(order_id: str) -> dict:
    """Look up an order of the Larch & Lantern shop by its id.

    Args:
        order_id: The order id, for example "LL-48213".

    Returns:
        The order: status, items, totals in USD, carrier, tracking
        number and dates, or {"error": ...} for an unknown id.
    """
    oid = _norm_id(order_id)
    if oid not in ORDERS:
        return _unknown(order_id)
    order = _copy(ORDERS[oid])
    order.pop("events", None)
    return order


def track_parcel(order_id: str) -> dict:
    """Track the parcel of an order with its carrier.

    Args:
        order_id: The order id, for example "LL-48213".

    Returns:
        The carrier, tracking number, latest scan, all scans and the
        estimated delivery, or {"error": ...} for an unknown id.
    """
    oid = _norm_id(order_id)
    if oid not in ORDERS:
        return _unknown(order_id)
    o = ORDERS[oid]
    if o["status"] == "processing":
        return {"order_id": oid, "status": "processing",
                "message": "Not shipped yet. Orders placed by 13:00 PT on "
                           "a business day ship the same day."}
    if o["status"] == "cancelled":
        return {"order_id": oid, "status": "cancelled",
                "message": "This order was cancelled before it shipped."}
    events = _copy(o["events"])
    last = events[-1]
    out: dict[str, Any] = {"order_id": oid, "carrier": o["carrier"],
                           "tracking": o["tracking"],
                           "status": last["status"], "last_scan": last,
                           "events": events}
    if o["status"] == "shipped":
        quiet = _business_days(last["date"], TODAY)
        out["estimated_delivery"] = o["estimated_delivery"]
        out["business_days_since_last_scan"] = quiet
        out["stuck"] = quiet >= 5
    else:
        out["delivered"] = o["delivered"]
    return out


def _product_rows() -> list[dict[str, Any]]:
    from .data import products
    return products()


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def product_info(name: str) -> dict:
    """Find a product in the catalog by name (fuzzy match).

    Args:
        name: The product name or part of it, for example "Ridge 2
            tent" or "Spark 2 stove".

    Returns:
        The catalog entry (sku, name, category, price in USD, weight
        in grams, rating, stock, clearance, warranty, description),
        or {"error": ..., "suggestions": [...]} when nothing matches.
    """
    rows = _product_rows()
    query = _words(name)
    if not query:
        return {"error": "Give a product name.", "suggestions": []}
    qset = set(query)
    scored = []
    for p in rows:
        words = set(_words(p["name"]))
        hit = len(qset & words) / len(qset)
        ratio = difflib.SequenceMatcher(
            None, " ".join(query), p["name"].lower()).ratio()
        # prefer the current model over the "(2025 Edition)" twin
        edition = 0.0 if p["clearance"] == ("2025" in qset) else -0.01
        scored.append((hit + 0.3 * ratio + edition, p))
    scored.sort(key=lambda s: (-s[0], s[1]["sku"]))
    best_score, best = scored[0]
    if best_score < 0.75:
        return {"error": f"No product matches {name!r}.",
                "suggestions": [p["name"] for _, p in scored[:3]]}
    out = {k: best[k] for k in ("sku", "name", "category", "price",
                                "weight_g", "rating", "stock",
                                "clearance", "warranty", "description")}
    out["in_stock"] = best["stock"] > 0
    return out


def start_return(order_id: str, reason: str) -> dict:
    """Start a return for a delivered order (checks the 30-day rule).

    Args:
        order_id: The order id, for example "LL-48213".
        reason: Why the customer returns it, for example "did not fit"
            or "zipper broke on the first day".

    Returns:
        The return id, the items, the label and the refund estimate in
        USD, or {"error": ...} when the order cannot be returned.
    """
    oid = _norm_id(order_id)
    if oid not in ORDERS:
        return _unknown(order_id)
    o = ORDERS[oid]
    status = o["status"]
    if status == "processing":
        return {"error": f"Order {oid} has not shipped yet, so it can "
                         "still be changed or cancelled instead."}
    if status == "shipped":
        return {"error": f"Order {oid} is on its way. A return can start "
                         "once it is delivered."}
    if status in ("cancelled", "returned"):
        return {"error": f"Order {oid} is {status}; there is nothing "
                         "left to return."}
    days = (_dt.date.fromisoformat(TODAY)
            - _dt.date.fromisoformat(o["delivered"])).days
    free = bool(_FREE_REASONS.search(str(reason)))
    if days > 30:
        tail = (" A faulty item is now a warranty claim." if free else "")
        return {"error": f"Order {oid} was delivered on {o['delivered']}, "
                         f"{days} days ago; the 30-day return window has "
                         f"closed.{tail}"}
    items = [i for i in o["items"] if "(2025 Edition)" not in i["name"]]
    final = [i["name"] for i in o["items"] if i not in items]
    if not items:
        return {"error": f"Order {oid} holds only clearance items, which "
                         "are final sale.", "final_sale": final}
    value = round(sum(i["price"] * i["qty"] for i in items), 2)
    deduction = 0.0 if free else 6.95
    refund = value - deduction + (o["shipping"] if free else 0.0)
    out = {"return_id": f"R-{10000 + int(oid[-3:]) * 7 % 90000}",
           "order_id": oid,
           "items": [i["name"] for i in items],
           "reason": str(reason),
           "days_since_delivery": days,
           "label": "Prepaid Pinecrest Parcel label emailed to the "
                    "address on the order.",
           "return_shipping_deduction": deduction,
           "refund_estimate": round(refund, 2),
           "refund_timing": "Within 5 business days after the parcel "
                            "reaches the warehouse."}
    if final:
        out["final_sale_not_included"] = final
    return out


TOOLS = [get_order, track_parcel, product_info, start_return]
"""The four tools, for apply_chat_template(..., tools=TOOLS)."""

_BY_NAME = {f.__name__: f for f in TOOLS}


def call(name: str, arguments: dict | str | None = None) -> dict:
    """Run a tool call by name, as an agent loop does.

    arguments may be a dict or a JSON string. Unknown tools and bad
    arguments return {"error": ...} instead of raising.
    """
    if name not in _BY_NAME:
        return {"error": f"Unknown tool {name!r}; tools: "
                         + ", ".join(_BY_NAME)}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError as e:
            return {"error": f"Arguments are not valid JSON: {e}"}
    try:
        return _BY_NAME[name](**(arguments or {}))
    except TypeError as e:
        return {"error": f"Bad arguments for {name}: {e}"}
