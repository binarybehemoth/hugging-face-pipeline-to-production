import json

from transformers.utils import get_json_schema


def change_order(order_id: str, items: list[str],
                 qty: int | None = None,
                 shipping: str = "standard") -> dict:
    """Change an order that has not shipped yet.

    Args:
        order_id: The order id, for example "LL-48213".
        items: The product names to keep in the order.
        qty: How many of each item; None keeps the counts.
        shipping: The speed. (choices: ["standard", "express"])
    """


fn = get_json_schema(change_order)["function"]
print(fn["description"], fn["parameters"]["required"])
for name, p in fn["parameters"]["properties"].items():
    p.pop("description")
    print(f"  {name:8}", json.dumps(p))
