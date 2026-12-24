"""The order desk: orders, the four tools, call()."""

from __future__ import annotations

import inspect
import re
from collections import Counter

from lantern import shop


def test_orders():
    assert len(shop.ORDERS) == 60
    assert sorted(shop.ORDERS) == [f"LL-{n}" for n in range(48201, 48261)]
    assert Counter(o["status"] for o in shop.ORDERS.values()) == {
        "processing": 8, "shipped": 14, "delivered": 26, "returned": 6,
        "cancelled": 6}
    formats = {"Pinecrest Parcel": r"PP\d{10}", "Bluejay Express": r"BJX\d{9}",
               "Northstar Global Post": r"NS\d{9}US"}
    for o in shop.ORDERS.values():
        assert o["email"].endswith("@example.com")
        assert abs(o["total"] - o["subtotal"] - o["shipping"]) < 1e-6
        if o["tracking"]:
            assert re.fullmatch(formats[o["carrier"]], o["tracking"])
        assert o["placed"] <= shop.TODAY


def test_tools_have_schema_ready_docstrings():
    for f in shop.TOOLS:
        doc = inspect.getdoc(f)
        sig = inspect.signature(f)
        assert "Args:" in doc and "Returns:" in doc
        for name, p in sig.parameters.items():
            assert p.annotation in (str, "str")
            assert re.search(rf"^\s+{name}: ", doc, re.M), (f.__name__, name)


def test_get_order_and_track():
    o = shop.get_order("ll48213")
    assert o["order_id"] == "LL-48213" and "events" not in o
    assert shop.get_order("LL-99999") == {
        "error": "No order LL-99999 found. Order ids look like LL-48213."}
    t = shop.track_parcel("LL-48225")
    assert t["stuck"] is True and t["business_days_since_last_scan"] >= 5
    assert shop.track_parcel("LL-48201")["status"] == "processing"


def test_product_info():
    assert shop.product_info("Ridge 2 tent")["name"] == "Cairnway Ridge 2 Tent"
    assert shop.product_info("ridge 2 tent 2025")["clearance"] is True
    miss = shop.product_info("kayak paddle")
    assert "error" in miss and len(miss["suggestions"]) == 3


def test_start_return_rules():
    ok = shop.start_return("LL-48216", "did not fit")
    assert ok["return_id"].startswith("R-")
    assert ok["return_shipping_deduction"] == 6.95
    free = shop.start_return("LL-48216", "the zipper broke")
    assert free["return_shipping_deduction"] == 0.0
    assert "closed" in shop.start_return("LL-48203", "too big")["error"]
    assert "clearance" in shop.start_return("LL-48206", "too big")["error"]
    assert "error" in shop.start_return("LL-48204", "too big")
    before = dict(shop.ORDERS["LL-48216"])
    shop.start_return("LL-48216", "did not fit")
    assert shop.ORDERS["LL-48216"] == before  # nothing changes


def test_call():
    assert shop.call("get_order", {"order_id": "LL-48201"})["status"] == \
        "processing"
    assert shop.call("get_order", '{"order_id": "LL-48201"}')["status"] == \
        "processing"
    assert "error" in shop.call("nope", {})
    assert "error" in shop.call("get_order", {"x": 1})
    assert "error" in shop.call("get_order", "{not json")
